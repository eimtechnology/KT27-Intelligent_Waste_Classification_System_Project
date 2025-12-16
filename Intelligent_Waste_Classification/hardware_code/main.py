"""
Minimal Smart Trash Hardware Controller

Commands:
    '1' - General Waste Bin (GPIO 20)
    '2' - Organic Waste Bin (GPIO 17)
    '3' - Recyclables Bin (GPIO 16)
    '4' - Reserved (no action)
    'test' - Test bins 1/2/3 sequentially
    'ping' - Reply with 'pong'
    'status' - Return simple status
"""

import machine
import time
import json
from machine import Pin, PWM, UART

try:
    import uselect as select  # MicroPython
except Exception:
    try:
        import select          # CPython/Thonny
    except Exception:
        select = None

import sys


class ServoController:
    def __init__(self):
        # USB serial port
        self.usb = None
        usb_vcp_cls = getattr(machine, "USB_VCP", None)
        if usb_vcp_cls:
            try:
                self.usb = usb_vcp_cls()
            except Exception:
                self.usb = None

        # UART0 (optional)
        self.uart = None
        try:
            self.uart = UART(0, baudrate=115200, tx=Pin(0), rx=Pin(1))
        except Exception:
            self.uart = None

        # Servo configuration
        self.servo_freq = 50
        self.closed_angle = 110
        self.open_angle = 160
        self.enable_pin = Pin(14, Pin.OUT)
        self.enable_pin.value(0)

        self.pin_garbage = Pin(20, Pin.OUT)
        self.pin_organic = Pin(17, Pin.OUT)
        self.pin_recyclable = Pin(16, Pin.OUT)

        self.servo_garbage = None
        self.servo_organic = None
        self.servo_recyclable = None

        self.mapping = {
            "1": ("garbage", "General Waste Bin", self.pin_garbage),
            "2": ("organic", "Organic Waste Bin", self.pin_organic),
            "3": ("recyclable", "Recyclables Bin", self.pin_recyclable),
            "4": (None, "Hazardous Waste (no action)", None),
        }

    # --- Servo Helper Functions -------------------------------------------

    def angle_to_duty(self, angle):
        """Convert angle to PWM duty cycle"""
        angle = max(0, min(180, int(angle)))
        servo_min = 1802   # 0 degrees
        servo_max = 7864   # 180 degrees
        duty = servo_min + (servo_max - servo_min) * angle // 180
        return max(0, min(65535, duty))

    def enable_servos(self):
        """Enable servo power and create PWM objects"""
        self.enable_pin.value(1)
        time.sleep(0.05)
        if self.servo_garbage is None:
            self.servo_garbage = PWM(self.pin_garbage, freq=self.servo_freq)
        if self.servo_organic is None:
            self.servo_organic = PWM(self.pin_organic, freq=self.servo_freq)
        if self.servo_recyclable is None:
            self.servo_recyclable = PWM(self.pin_recyclable, freq=self.servo_freq)

    def disable_servos(self):
        """Disable servo power and release PWM objects"""
        for pwm in (self.servo_garbage, self.servo_organic, self.servo_recyclable):
            if pwm:
                try:
                    pwm.duty_u16(0)
                    pwm.deinit()
                except Exception:
                    pass
        self.servo_garbage = self.servo_organic = self.servo_recyclable = None
        self.enable_pin.value(0)

    def set_servo(self, servo, angle):
        """Set servo to specified angle"""
        if servo:
            servo.duty_u16(self.angle_to_duty(angle))

    def move_bin(self, key):
        """Open and close the specified bin"""
        info = self.mapping.get(key)
        if not info:
            print("Unknown command:", key)
            return False

        servo_id, name, pin = info
        if servo_id is None:
            print("Command requires no action:", key, name)
            return False

        self.enable_servos()
        try:
            servo = {
                "garbage": self.servo_garbage,
                "organic": self.servo_organic,
                "recyclable": self.servo_recyclable,
            }[servo_id]

            self.set_servo(servo, self.open_angle)
            print("Opening ->", name)
            time.sleep(2.0)

            self.set_servo(servo, self.closed_angle)
            time.sleep(0.2)
            print("Closing ->", name)
            return True
        finally:
            self.disable_servos()

    # --- Serial Reception -------------------------------------------------

    def _parse_command(self, text):
        """Parse and validate command"""
        text = text.strip().lower()
        if text in ("1", "2", "3", "4", "test", "ping", "status"):
            return text
        return None

    def _read_from(self, source):
        """Read from a serial source"""
        if not source or not getattr(source, "any", None):
            return None
        if not source.any():
            return None
        try:
            data = source.read()
            if data:
                return self._parse_command(data.decode("utf-8", "ignore"))
        except Exception:
            return None
        return None

    def receive_command(self):
        """Receive command from stdin, USB, or UART"""
        cmd = None
        if select:
            try:
                r, _, _ = select.select([sys.stdin], [], [], 0)
                if r:
                    cmd = self._parse_command(sys.stdin.readline())
                    if cmd:
                        return cmd
            except Exception:
                pass
        cmd = self._read_from(self.usb)
        if cmd:
            return cmd
        return self._read_from(self.uart)

    # --- Status Feedback --------------------------------------------------

    def send_status(self, payload):
        """Send status message to host"""
        msg = (json.dumps(payload) + "\n").encode()
        try:
            print(json.dumps(payload))
        except Exception:
            pass
        for link in (self.usb, self.uart):
            if link:
                try:
                    link.write(msg)
                except Exception:
                    pass

    # --- Main Logic -------------------------------------------------------

    def handle_command(self, cmd):
        """Process received command"""
        if cmd in ("1", "2", "3", "4"):
            success = self.move_bin(cmd)
            self.send_status({
                "type": "classification_result",
                "command": cmd,
                "bin_opened": success,
                "timestamp": time.time(),
            })
        elif cmd == "test":
            for key in ("1", "2", "3"):
                self.move_bin(key)
                time.sleep(0.5)
        elif cmd == "ping":
            self.send_status({"type": "pong", "timestamp": time.time()})
        elif cmd == "status":
            self.send_status({"type": "system_status", "status": "ready", "timestamp": time.time()})

    def run(self):
        """Main run loop"""
        print("Minimal servo controller ready. Send 1/2/3/4/test/ping/status")
        while True:
            try:
                cmd = self.receive_command()
                if cmd:
                    print("Received command:", cmd)
                    self.handle_command(cmd)
                time.sleep(0.05)
            except KeyboardInterrupt:
                print("Stopped")
                break
            except Exception as e:
                print("Error:", e)
                time.sleep(0.5)


if __name__ == "__main__":
    controller = ServoController()
    controller.run()

