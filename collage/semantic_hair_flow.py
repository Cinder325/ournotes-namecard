"""R00/R07/R35/R42: pose-aware hair directions for native-word placement.

The source tensor is useful inside crown/bangs, where actual strand contrast
is present. Below the eyes, shoulder and neck boundaries are not hair strand
directions. Side/back hair therefore follows a pose-relative fall prior,
retaining only source/boundary deviations reasonably close to that fall.
This field ranks placements only; no game sprite or source pixel is edited.
"""
import cv2
import numpy as np

from .region_flow import boundary_hair_flow


def _axial_blend(a,b,weight):
    u=(1-weight)*np.cos(2*a)+weight*np.cos(2*b)
    v=(1-weight)*np.sin(2*a)+weight*np.sin(2*b)
    return .5*np.arctan2(v,u)


def _axial_difference(angle,reference):
    return .5*np.arctan2(np.sin(2*(angle-reference)),np.cos(2*(angle-reference)))


def source_semantic_hair_flow(source,hair,eyes):
    """Return image-coordinate axial radians, validity, and a bounded report.

    Eye centres orient the fall direction. This is an observed-mask direction
    heuristic, not a new hair segmenter or a claim of character recognition.
    """
    source=np.asarray(source,np.float32);hair=np.asarray(hair,bool)
    centres=np.asarray([eye['center'] for eye in eyes],float)
    if source.shape!=(*hair.shape,3) or not hair.any() or centres.shape!=(2,2):
        raise ValueError('Aligned source, nonempty hair, and two eye centres required')
    if not np.isfinite(source).all() or not np.isfinite(centres).all():
        raise ValueError('Finite source and eye centres required')
    centres=centres[np.argsort(centres[:,0])]
    across_axis=centres[1]-centres[0];gap=float(np.linalg.norm(across_axis))
    if gap<4:raise ValueError('Distinct source eye centres required')
    across_axis/=gap
    fall_axis=np.array([-across_axis[1],across_axis[0]])
    if fall_axis[1]<0:fall_axis=-fall_axis
    fall=float(np.arctan2(fall_axis[1],fall_axis[0]))
    yy,xx=np.indices(hair.shape);mid=centres.mean(0)
    across=(xx-mid[0])*across_axis[0]+(yy-mid[1])*across_axis[1]
    down=(xx-mid[0])*fall_axis[0]+(yy-mid[1])*fall_axis[1]

    gray=cv2.cvtColor(source,cv2.COLOR_RGB2GRAY)
    gray=cv2.GaussianBlur(gray,(0,0),1.5)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0);gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    jxx=cv2.GaussianBlur(gx*gx,(0,0),3.)
    jxy=cv2.GaussianBlur(gx*gy,(0,0),3.)
    jyy=cv2.GaussianBlur(gy*gy,(0,0),3.)
    strength=np.hypot(jxx-jyy,2*jxy)
    coherence=strength/np.maximum(jxx+jyy,1e-8)
    tensor=.5*np.arctan2(2*jxy,jxx-jyy)+np.pi/2
    inside=cv2.distanceTransform(np.uint8(hair),cv2.DIST_L2,5)
    reliable=hair&(inside>=4)&(coherence>.25)&(jxx+jyy>.0001)
    prior,_,prior_report=boundary_hair_flow(hair)

    # No fixed screenshot coordinates: the eye line separates the front/crown
    # from descending side/back hair, with a soft, pose-relative transition.
    below=np.clip((down+gap*.05)/(gap*.35),0,1)
    outer=np.clip((abs(across)-gap*.75)/(gap*.35),0,1)
    outer*=np.clip((down+gap*.65)/(gap*.30),0,1)
    side_weight=np.maximum(below,outer)
    crown_weight=np.where(reliable,np.clip(coherence*.98,0,.96),0.)
    crown=_axial_blend(prior,tensor,crown_weight)

    deviation=_axial_difference(tensor,fall)
    fall_supported=reliable&(abs(deviation)<np.deg2rad(35.))
    side=_axial_blend(np.full(hair.shape,fall),tensor,np.where(fall_supported,.6,0.))
    boundary_deviation=_axial_difference(prior,fall)
    boundary_supported=hair&(abs(boundary_deviation)<np.deg2rad(35.))
    side=_axial_blend(side,prior,np.where(boundary_supported,.2,0.))
    angle=_axial_blend(crown,side,side_weight).astype(np.float32)
    angle=np.where(hair,angle,fall).astype(np.float32)
    stable=hair&np.isfinite(angle)
    suppressed=reliable&(side_weight>.8)&(abs(deviation)>np.deg2rad(55.))
    return angle,stable,dict(route='source_bangs_pose_relative_side_fall',
        source_crown_tensor_pixels=int((reliable&(side_weight<.2)).sum()),
        side_back_fall_pixels=int((hair&(side_weight>.8)).sum()),
        rejected_horizontal_body_edge_pixels=int(suppressed.sum()),
        eye_axis=across_axis.tolist(),fall_axis=fall_axis.tolist(),
        lower_hair_max_retained_tensor_deviation_degrees=35.,
        prior=prior_report,analysis_only=True,source_rgb_modified=False,
        not_a_hair_segmenter=True)
