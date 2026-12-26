import unittest
import numpy as np
from analytics import Room, posture, signals


class TestRoom(unittest.TestCase):
    def setUp(self):
        self.room = Room()

    def update(self, now, *distances):
        return self.room.update([(i, d, 'Upright') for i, d in enumerate(distances)], now)

    def test_initial(self):
        counts, events = self.update(0, .2, -.2)
        self.assertEqual((counts['Upright'], events, len(self.room.entered)), (1, [], 0))

    def test_crossing(self):
        self.update(0, -.1, .1)
        self.assertEqual(self.update(.2, .1, -.1)[1], ['Entry #0', 'Exit #1'])

    def test_linger(self):
        self.update(0, -.1)
        self.assertFalse(self.update(.1, .02)[1])
        self.assertFalse(self.update(.2, -.01)[1])

    def test_return(self):
        self.update(0, -.1)
        self.update(.1, .1)
        self.update(.2, -.1)
        self.assertEqual(self.update(.3, .1)[1], ['Entry #0'])
        self.assertEqual(len(self.room.entered), 1)

    def test_gap(self):
        self.update(0, .1)
        self.assertEqual(self.update(.4)[0]['Upright'], 1)
        self.assertFalse(self.update(1)[0])

    def test_pose(self):
        p = np.zeros((17, 3))
        self.assertEqual(posture(p), 'Unknown')
        p[[11, 13, 15]] = [[1, 5, 1], [6, 5, 1], [6, 10, 1]]
        self.assertEqual(posture(p), 'Seated')
        p[11] = [6, 0, 1]
        self.assertEqual(posture(p), 'Upright')

    def test_image(self):
        frame = np.zeros((270, 480, 3), np.uint8)
        prev, motion, blurry, bright = signals(frame, None, 60, 145)
        self.assertEqual((motion, blurry, bright), (False, True, False))
        frame[:, :350] = 255
        self.assertEqual(signals(frame, prev, 60, 145)[1:], (True, False, True))


if __name__ == '__main__':
    unittest.main()