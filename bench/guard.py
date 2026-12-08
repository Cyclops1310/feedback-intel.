import threading
import time

import psutil


class SuspendGuard(threading.Thread):
    """Flags the run if the machine slept or ran on battery: either makes wall-clock throughput meaningless."""

    def __init__(self):
        super().__init__(daemon=True)
        self.problems: list[str] = []
        self.stop = False

    def run(self) -> None:
        last = time.time()
        while not self.stop:
            time.sleep(1)
            now = time.time()
            if now - last > 10:
                self.problems.append(f"machine suspended for ~{now - last:.0f}s")
            battery = psutil.sensors_battery()
            if battery is not None and not battery.power_plugged and "on battery" not in self.problems:
                self.problems.append("on battery")
            last = now
