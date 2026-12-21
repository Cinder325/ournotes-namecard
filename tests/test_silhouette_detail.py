"""Small native fixtures. Never include a player's material library or screenshots."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from collage.assets import Asset
from collage.render import Renderer
from collage.silhouette import prepare_silhouette_target, SilhouettePlanner
from collage.silhouette_detail import paired_target
from collage.subject import extract_subject


class SilhouetteDetailTests(unittest.TestCase):
    def test_binary_frames_keep_the_original_mass_and_hole(self):
        image = np.ones((144, 256, 3), np.float32)
        image[13:130, 58:175] = 0
        image[48:58, 93:115] = 1
        for mask in (None, image.mean(2) < .5):
            goal, report = prepare_silhouette_target(image, mask, detail=True)
            np.testing.assert_array_equal(goal, image)
            self.assertNotIn('detail', report)

    def test_close_up_keeps_observed_eyes_mouth_and_cheek(self):
        pic = np.full((144, 256, 3), (.23, .14, .31), np.float32)
        mask = np.zeros(pic.shape[:2], np.uint8)
        cv2.ellipse(mask, (128, 70), (77, 72), 0, 0, 360, 1, -1)
        cv2.ellipse(pic, (128, 76), (48, 52), 0, 0, 360, (.76, .5, .56), -1)
        for x in (104, 152):
            cv2.ellipse(pic, (x, 62), (10, 6), 0, 0, 360, (.09, .09, .18), -1)
        cv2.ellipse(pic, (128, 95), (7, 3), 0, 0, 360, (.18, .05, .14), -1)
        goal, report = prepare_silhouette_target(pic, mask > 0, detail=True)
        self.assertEqual(len(report['detail']['features_xywh']), 3)
        self.assertTrue(all(goal[y, x, 0] == 0 for x, y in [(104, 62), (152, 62), (128, 95)]))
        self.assertEqual(goal[77, 126, 0], 1)

    def test_separate_heads_and_crossed_arms_use_real_counted_sheets(self):
        image = np.zeros((144, 256, 3), np.uint8)
        for x in (65, 188):
            cv2.circle(image, (x, 37), 23, (41, 20, 69), -1)
            cv2.rectangle(image, (x-26, 52), (x+26, 142), (36, 30, 49), -1)
        cv2.line(image, (59, 85), (189, 74), (199, 131, 98), 12)
        def prediction(half, model):
            return (half[:,:,0] > 0).astype(np.float32), []
        with patch('collage.subject.neural_mask', side_effect=prediction):
            cut, meta = extract_subject(image, 'u2netp_grabcut', 'fixture', paired=True)
        self.assertTrue(meta['paired_subjects'])
        np.testing.assert_array_equal(image, cut[:,:,:3])
        goal = paired_target(image.astype(np.float32)/255, cut[:,:,3] > 0)
        paper = np.ones((54,96,4), np.float32)
        ink = paper.copy()
        ink[:,:,:3] = .05
        assets = {k:Asset(k,k,'background',None,art,art[0,0,:3],False,
                          (96,54),(0,0,96,54),'fixture',auxiliary=True)
                  for k,art in [('black',ink), ('paper',paper)]}
        sizes = {'asset_limits':{k:{'minimum_visible_width':.106} for k in assets}}
        planner = SilhouettePlanner(assets,goal,sizes,detail={'input':'pair'})
        layers,_ = planner.run(82)
        self.assertTrue(0 < len(layers) <= 82)
        self.assertTrue(all(.106 <= p['width'] <= 1 and p['asset_key'] in assets for p in layers))
        renderer = Renderer(assets,816,459)
        self.assertTrue(all(v['visible_fraction'] > 0 for v in renderer.visibility(layers)))
        image = cv2.resize(renderer.render(layers), (256,144))
        self.assertTrue(image[37,65,0] < .5 < image[37,125,0] and image[37,188,0] < .5)
