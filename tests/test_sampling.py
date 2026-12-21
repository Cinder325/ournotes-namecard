"""All fixtures are generated in a temporary directory. No game assets or device."""
from pathlib import Path
import base64
import tempfile
import unittest

import cv2
import numpy as np

from namecard_studio import sampling
from namecard_studio.engine import options
from namecard_studio.video_export import held_frames


class VideoSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.path=Path(temp.name)/'anchors.avi'
        encoder=cv2.VideoWriter(str(cls.path),cv2.VideoWriter_fourcc(*'MJPG'),30,(96,64))
        if not encoder.isOpened():raise RuntimeError('MJPG test codec unavailable')
        try:
            for i in range(120):
                encoder.write(np.full((64,96,3),40+4*(i//4)*1.75,np.uint8))
        finally:encoder.release()
        cls.info=sampling.source_info(cls.path)

    def test_one_choice_per_real_frame_and_no_49_or_90_limit(self):
        self.assertEqual(self.info['frames'],120)
        for style in ('portrait_card','silhouette'):
            for extra in (dict(sampling='all'),dict(fps=30),dict(frame_ids=list(range(120)))):
                ids=sampling.select_frames(self.path,self.info,options(dict(style=style,**extra)))
                self.assertEqual(list(ids),list(range(120)))
        for bad in (dict(fps=31),dict(times=[.01,.011]),dict(frame_ids=[120]),
                    dict(frame_ids=[1,1]),dict(sampling='manual'),dict(max_frames=0)):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                sampling.select_frames(self.path,self.info,options(bad))

    def test_hold_centres_are_distinct_from_playback_boundaries(self):
        starts={}
        ids=sampling.select_frames(self.path,self.info,options({'sampling':'smart'}),starts=starts)
        self.assertEqual(ids,list(range(1,120,4)))
        self.assertEqual([starts[i] for i in ids],list(range(0,120,4)))
        rec=sampling.recommendation(self.path,self.info)
        self.assertEqual((rec['stride'],rec['rate']),(4,7.5))
        rows=[dict(source_index=i,time=i/30,hold_start=starts[i]) for i in (1,9,117)]
        self.assertEqual([n for _,n in held_frames(rows,30,0,120)],[8,108,4])

    def test_mixed_transition_skipped_but_distinct_single_frame_kept(self):
        a=np.zeros((72,128,3),np.uint8);b=255-a
        c=a.copy();c[:,64:]=255
        source=[a,a,np.uint8(b*.5),b,b,c,a]
        self.assertEqual(list(sampling.holds(enumerate(source))),[(0,2),(3,5),(5,6),(6,7)])

    def test_tail_page_and_ordered_manual_decode(self):
        page=sampling.thumbnail_page(self.path,118,12)
        self.assertEqual([p['index'] for p in page],[118,119])
        self.assertTrue(base64.b64decode(page[-1]['image']).startswith(b'\xff\xd8'))
        with sampling.video(self.path) as cap:
            ids=sampling.frame_indices(cap,[0,.5/30,.55,3.99])
            self.assertEqual(ids,[0,1,17,119])
            rows=list(sampling.read_frames(cap,ids))
            for i,img in rows:self.assertLess(abs(img.mean()-(40+7*(i//4))),3)
        for start,n in ((-1,10),(120,10),(0,17),(0,0)):
            with self.assertRaises(ValueError):sampling.thumbnail_page(self.path,start,n)

    def test_clip_duration_and_selected_video_holds(self):
        ids=sampling.select_frames(self.path,self.info,options(dict(fps=10,start_seconds=2.,duration=.5)))
        self.assertEqual(ids,[60,63,66,69,72])
        manual=options(dict(sampling='manual',start_seconds=2.,duration=.5,frame_ids=[63,72]))
        self.assertEqual(sampling.select_frames(self.path,self.info,manual),[63,72])
        for outside in ([59,63],[63,75]):
            with self.assertRaisesRegex(ValueError,'超出片段'):
                sampling.select_frames(self.path,self.info,dict(manual,frame_ids=outside))
        rows=[dict(source_index=i,time=i/30) for i in (63,72)]
        self.assertEqual([n for _,n in held_frames(rows,30,60,75)],[12,3])
        with self.assertRaises(ValueError):list(held_frames(rows,30,64,75))
        with self.assertRaises(ValueError):list(held_frames(rows[::-1],30,60,75))
