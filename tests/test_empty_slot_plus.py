import unittest
import cv2
import numpy as np
from editor.session import empty_slot_plus


class EmptySlotPlusTests(unittest.TestCase):
    def fixture(self,colour=(205,140,80)):
        image=np.full((200,300,3),colour,np.uint8)
        cv2.rectangle(image,(147,90),(151,112),(155,155,155),-1)
        cv2.rectangle(image,(138,99),(160,103),(155,155,155),-1)
        return image,[30,35,240,132]

    def test_actual_cross_with_different_blue_gradients(self):
        for colour in ((205,140,80),(175,110,65),(230,155,95)):
            image,slot=self.fixture(colour)
            self.assertIsNotNone(empty_slot_plus(image,slot))

    def test_artwork_on_white_card_is_not_new(self):
        image,slot=self.fixture((250,250,250))
        self.assertIsNone(empty_slot_plus(image,slot))

    def test_plain_empty_blue_area_is_not_new(self):
        image,slot=self.fixture();image[:]=(205,140,80)
        self.assertIsNone(empty_slot_plus(image,slot))

    def test_diagonal_mark_cannot_be_a_plus(self):
        image,slot=self.fixture();image[:]=(205,140,80)
        cv2.line(image,(138,90),(160,112),(155,155,155),5)
        cv2.line(image,(138,112),(160,90),(155,155,155),5)
        self.assertIsNone(empty_slot_plus(image,slot))


if __name__=='__main__':unittest.main()
