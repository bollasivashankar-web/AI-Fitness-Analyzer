class SquatCounter:
    def __init__(self):
        self.counter = 0
        self.stage = None

    def update(self, knee_angle):
        if knee_angle > 150:
            self.stage = "up"

        if knee_angle < 100 and self.stage == "up":
            self.stage = "down"
            self.counter += 1

        return self.counter
