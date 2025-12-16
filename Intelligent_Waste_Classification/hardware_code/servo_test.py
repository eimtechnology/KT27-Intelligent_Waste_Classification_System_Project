"""
Three Servo Test Program
Tests all three servo motors for the waste classification system

GPIO Configuration:
    - GPIO 20: General Waste Bin Servo
    - GPIO 17: Organic Waste Bin Servo  
    - GPIO 16: Recyclables Bin Servo
    - GPIO 14: Servo Power Enable
"""

import machine
import time
from machine import Pin, PWM


class ServoTester:
    """Servo testing class for three waste bin servos"""
    
    def __init__(self):
        # Servo parameters
        self.servo_freq = 50
        self.closed_angle = 110
        self.open_angle = 160
        
        # Servo duty cycle calibration
        self.servo_min_duty = 1802   # 0 degrees
        self.servo_max_duty = 7864   # 180 degrees
        
        # Power enable pin
        self.enable_pin = Pin(14, Pin.OUT)
        self.enable_pin.value(0)
        
        # Servo pins
        self.pins = {
            'garbage': Pin(20, Pin.OUT),
            'organic': Pin(17, Pin.OUT),
            'recyclable': Pin(16, Pin.OUT)
        }
        
        # Servo names for display
        self.names = {
            'garbage': 'General Waste Bin (GPIO 20)',
            'organic': 'Organic Waste Bin (GPIO 17)',
            'recyclable': 'Recyclables Bin (GPIO 16)'
        }
        
        # PWM objects (created when needed)
        self.servos = {
            'garbage': None,
            'organic': None,
            'recyclable': None
        }
    
    def angle_to_duty(self, angle):
        """Convert angle (0-180) to PWM duty cycle"""
        angle = max(0, min(180, int(angle)))
        duty = self.servo_min_duty + (self.servo_max_duty - self.servo_min_duty) * angle // 180
        return max(0, min(65535, duty))
    
    def enable_power(self):
        """Enable servo power"""
        self.enable_pin.value(1)
        time.sleep(0.1)
        print("Servo power enabled")
    
    def disable_power(self):
        """Disable servo power"""
        for key in self.servos:
            if self.servos[key]:
                try:
                    self.servos[key].duty_u16(0)
                    self.servos[key].deinit()
                except Exception:
                    pass
                self.servos[key] = None
        
        self.enable_pin.value(0)
        print("Servo power disabled")
    
    def create_pwm(self, key):
        """Create PWM object for specified servo"""
        if self.servos[key] is None:
            self.servos[key] = PWM(self.pins[key], freq=self.servo_freq)
        return self.servos[key]
    
    def set_angle(self, key, angle):
        """Set servo to specified angle"""
        servo = self.create_pwm(key)
        if servo:
            servo.duty_u16(self.angle_to_duty(angle))
            print(f"  Set {key} to {angle} degrees")
    
    def test_single_servo(self, key):
        """Test a single servo"""
        name = self.names.get(key, key)
        print(f"\n{'='*50}")
        print(f"Testing: {name}")
        print('='*50)
        
        self.enable_power()
        
        try:
            # Open position
            print(f"Opening to {self.open_angle} degrees...")
            self.set_angle(key, self.open_angle)
            time.sleep(2.0)
            
            # Close position
            print(f"Closing to {self.closed_angle} degrees...")
            self.set_angle(key, self.closed_angle)
            time.sleep(1.0)
            
            print(f"Test complete: {name}")
            return True
            
        except Exception as e:
            print(f"Test failed: {e}")
            return False
        finally:
            self.disable_power()
    
    def test_all_servos(self):
        """Test all three servos sequentially"""
        print("\n" + "="*60)
        print("FULL SERVO TEST - Testing all three servos")
        print("="*60)
        
        results = {}
        
        for key in ['garbage', 'organic', 'recyclable']:
            results[key] = self.test_single_servo(key)
            time.sleep(0.5)
        
        # Print summary
        print("\n" + "="*60)
        print("TEST RESULTS SUMMARY")
        print("="*60)
        
        passed = 0
        for key, success in results.items():
            status = "PASSED" if success else "FAILED"
            print(f"  {self.names[key]}: {status}")
            if success:
                passed += 1
        
        print(f"\nTotal: {passed}/3 tests passed")
        
        if passed == 3:
            print("All servo tests passed!")
        else:
            print("Some tests failed. Check hardware connections.")
        
        return passed == 3


def main():
    """Main entry point"""
    print("="*60)
    print("THREE SERVO TEST PROGRAM")
    print("Intelligent Waste Classification System")
    print("="*60)
    print("\nGPIO Configuration:")
    print("  - GPIO 20: General Waste Bin")
    print("  - GPIO 17: Organic Waste Bin")
    print("  - GPIO 16: Recyclables Bin")
    print("  - GPIO 14: Servo Power Enable")
    print()
    
    tester = ServoTester()
    
    # Run quick test by default
    tester.test_all_servos()
    
    print("\nTest program finished!")


if __name__ == "__main__":
    main()

