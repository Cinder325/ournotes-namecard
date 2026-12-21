"""Read actual editor handles and canvas geometry; no network or model calls."""
import math
from itertools import product
from pathlib import Path
import cv2
import numpy as np
from device import ROOT
from .profile import execution_profile


def rotate_vector(vector,angle):
    a=math.radians(angle);x,y=vector
    return np.array([x*math.cos(a)+y*math.sin(a),-x*math.sin(a)+y*math.cos(a)])


def angle_error(target,actual):return (target-actual+180)%360-180


def read_template(file,size,stage):
    """Check the same image bytes and pixel dimensions used for matching."""
    try:
        raw=(ROOT/file).read_bytes()
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR) if raw else None
    except (OSError,cv2.error) as exc:
        raise ValueError(f'Cannot read template {file} (setup stage: {stage})') from exc
    if image is None:
        raise ValueError(f'Cannot decode template {file} (setup stage: {stage})')
    if size and image.shape[:2]!=(size[1],size[0]):
        raise ValueError(f'Invalid template {file}, expected {size[0]}x{size[1]} (setup stage: {stage})')
    return image


def check_anchor(item,stage):
    if not item or not item.get('file') or len(item.get('roi',[]))!=4:
        raise ValueError(f'Missing template or ROI (setup stage: {stage})')
    x,y,w,h=item['roi']
    if not all(type(n) is int for n in item['roi']) or not (0<=x<x+w<=1280 and 0<=y<y+h<=720):
        raise ValueError(f'Invalid template ROI: {item["file"]}')
    for file in [item['file'],*item.get('alternatives',[])]:
        read_template(file,(w,h),stage)


class EditorVision:
    def __init__(self,profile):
        self.profile=execution_profile(profile);self.templates={}
        if 'handles' not in profile:raise ValueError('Missing handle templates (setup stage: handles)')
        for name,item in profile['handles'].items():
            if not item.get('file'):raise ValueError(f'Missing {name} template (setup stage: handles)')
            self.templates[name]=(read_template(item['file'],None,'handles'),item)

    def check_new_card_templates(self,device,plan,assets):
        from .view import needs_smaller_view
        for name in ('duplicate','delete','scale','rotate'):
            if name not in self.templates:raise ValueError(f'Missing {name} template (setup stage: handles)')
            image,item=self.templates[name]
            if image.shape[:2]!=(40,40) or item.get('center_offset')!=[20,20]:
                raise ValueError(f'Invalid {name} template: {item["file"]} (setup stage: handles)')
        transport=device.settings.get('editor_transport',{})
        anchors=device.anchors
        if len(anchors)<2:raise ValueError('Two editor templates are required (setup stage: editor)')
        for anchor in anchors:check_anchor(anchor,'editor')
        check_anchor(self.profile.get('panel_anchor'),'layer-panel')
        text=transport.get('stamp_text_anchors',[])
        if len(text)>=2 and any(a.get('category')==2 and a.get('kind')=='stamp' for a in plan['assets'].values()):
            for anchor in text:check_anchor(anchor,'stamp_text_anchors')
        # Use the same transport override as prepare_view, including legacy
        # profiles which only have fast_zoomminus and no zoom_out_anchor.
        if needs_smaller_view(plan,assets,self.profile):
            zoom=next((a for a in transport.get('anchors',[]) if Path(a['file']).stem=='fast_zoomminus'),None)
            zoom=zoom or self.profile.get('zoom_out_anchor')
            if not zoom or zoom.get('roi')!=[764,24,30,30]:
                raise ValueError('Missing calibrated zoom-out template (setup stage: editor)')
            check_anchor(zoom,'editor')

    def selection(self,frame,hint=None):
        partial=None
        if hint:
            local=self.partial_selection(frame,hint)
            if local is not None and not local.get('inferred_handles'):return local
            partial=local
            if self.profile.get('joint_handle_fallback'):
                local=self.joint_four_corners(frame,hint)
                if local is not None:return local
            if self.profile.get('glyph_handle_tracking'):
                local=self.glyph_four_corners(frame,hint)
                if local is not None:return local
        x,y,w,h=self.profile.get('handle_search',[0,0,1280,640]);search=frame[y:y+h,x:x+w]
        candidates={}
        for name,(template,item) in self.templates.items():
            scores=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED);hits=[]
            for _ in range(3):
                _,score,_,location=cv2.minMaxLoc(scores)
                # Keep one marginal candidate only for joint four-corner
                # verification below; it can never stand alone as a handle.
                if score<min(.80,item.get('threshold',.86)):break
                hits.append((np.array([location[0]+x+item['center_offset'][0],location[1]+y+item['center_offset'][1]],float),float(score)))
                a,b=location;scores[max(0,b-25):b+26,max(0,a-25):a+26]=-2
            if not hits:continue
            candidates[name]=hits
        names=('duplicate','delete','scale','rotate');best=None;bestscore=-1
        for hits in (product(*(candidates[k] for k in names)) if all(k in candidates for k in names) else ()):
            points={k:v[0] for k,v in zip(names,hits)};scores={k:v[1] for k,v in zip(names,hits)}
            strong=[scores[k]>=self.templates[k][1].get('threshold',.86) for k in names]
            if sum(strong)<3:continue
            tl,tr,bl,br=[points[k] for k in names]
            horizontal=(tr-tl+br-bl)/2;vertical=(bl-tl+br-tr)/2
            outerw=np.linalg.norm(horizontal);outerh=np.linalg.norm(vertical)
            if min(outerw,outerh)<40 or np.linalg.norm(tl+br-tr-bl)>5:continue
            if abs(float(horizontal@vertical))/(outerw*outerh)>.05:continue
            score=sum(scores.values())
            if score<=bestscore:continue
            bestscore=score;center=(tl+tr+bl+br)/4
            best={'center':center.tolist(),'angle':math.degrees(math.atan2(-horizontal[1],horizontal[0])),
                  'outer_width':float(outerw),'outer_height':float(outerh),'handles':{k:v.tolist() for k,v in points.items()},'scores':scores,
                  'evidence':'four observed corners; three strong icons and one conditional icon' if not all(strong) else 'four observed selection handles'}
        if best:return best
        # Two icons can be the only ones on screen when the layer is larger than
        # the editable area (its other buttons sit above the canvas / behind the
        # toolbar). If exactly two are observed on one edge, the opposite edge is
        # reconstructed from the calibrated material aspect and the same
        # rectangle checks; the caller still verifies pose and artwork.
        if hint and len(candidates)==2:
            two=self.two_icon_reconstruction(hint,candidates)
            if two is not None:return two
        return partial

    def two_icon_reconstruction(self,hint,candidates):
        """Rebuild the opposite edge from two observed corners and the aspect.

        Only two buttons stay readable when a layer is larger than the editable
        area. The two measured corners fix one edge and the rectangle angle; the
        opposite edge is placed at the material's calibrated height/width. The
        reconstructed corners are reported as inferred and the caller still
        checks the pose and the artwork.
        """
        if not str(hint.get('source','')).startswith('measured_'):return None
        names=('duplicate','delete','scale','rotate')
        present=[n for n in names if n in candidates]
        if len(present)!=2:return None
        pairs={tuple(sorted(p)) for p in
               (('duplicate','delete'),('scale','rotate'),('duplicate','scale'),('delete','rotate'))}
        if tuple(sorted(present)) not in pairs:return None
        a,b=present
        pa,sa=max(candidates[a],key=lambda h:h[1]);pb,sb=max(candidates[b],key=lambda h:h[1])
        if any(score<self.templates[name][1].get('threshold',.86) for name,score in ((a,sa),(b,sb))):return None
        d=pb-pa;length=float(np.linalg.norm(d))
        if not np.isfinite(d).all() or length<40:return None
        hint_w=float(hint.get('outer_width') or 0);hint_h=float(hint.get('outer_height') or 0)
        if hint_w<=36 or hint_h<=36:return None
        aspect=(hint_w-36)/(hint_h-36)          # width / height of the inner box
        # Typed corner identities tell us which edge was observed. Derive the
        # direction from that actual edge, rather than forcing the hint angle.
        spans_width=set(present) in ({'duplicate','delete'},{'scale','rotate'})
        if spans_width:
            u=d/length;v=np.array([-u[1],u[0]])
            extent=(length-36)/aspect+36        # observed width -> material height
            direction=v;mapping={'duplicate':'scale','delete':'rotate','scale':'duplicate','rotate':'delete'}
            if a=='scale':direction=-direction
        else:
            v=d/length;u=np.array([v[1],-v[0]])
            extent=(length-36)*aspect+36        # observed height -> material width
            direction=u;mapping={'duplicate':'delete','scale':'rotate','delete':'duplicate','rotate':'scale'}
            if a=='delete':direction=-direction
        if not math.isfinite(extent) or extent<40:return None
        expected_span=hint_w if spans_width else hint_h
        measured_angle=math.degrees(math.atan2(-u[1],u[0]))
        if (abs(length-expected_span)>max(6.,expected_span*.05) or
                abs(angle_error(measured_angle,float(hint.get('angle') or 0)))>3.):return None
        shift=direction*extent
        points={a:pa,b:pb}
        for corner in (a,b):
            points[mapping[corner]]=points[corner]+shift
        if set(points)!=set(names):return None
        tl,tr,bl,br=[points[k] for k in names]
        horizontal=(tr-tl+br-bl)/2;vertical=(bl-tl+br-tr)/2
        ow=float(np.linalg.norm(horizontal));oh=float(np.linalg.norm(vertical))
        if min(ow,oh)<40 or np.linalg.norm(tl+br-tr-bl)>6 or abs(float(horizontal@vertical))/(ow*oh)>.05:return None
        return {'center':((tl+tr+bl+br)/4).tolist(),'angle':math.degrees(math.atan2(-horizontal[1],horizontal[0])),
                'outer_width':ow,'outer_height':oh,'handles':{k:val.tolist() for k,val in points.items()},
                'scores':{a:sa,b:sb},'inferred_handles':sorted({mapping[a],mapping[b]}),
                'translation_only_recovery':True,
                'evidence':'two observed icons on one edge; opposite edge reconstructed using retained native aspect; translation recovery only'}

    def glyph_four_corners(self,frame,hint):
        """Four typed white glyphs, blue discs and one measured rectangle.

        Artwork outside the inner button disc is excluded from correlation.
        Each corner is still OBSERVED; no missing icon or planned pose is used
        to fabricate a button. Only local tracking of a known selection.
        """
        names=('duplicate','delete','scale','rotate');points={};scores={};shapes={};blue={}
        for name in names:
            template,item=self.templates[name];dx,dy=item['center_offset'];th,tw=template.shape[:2]
            cx,cy=hint['handles'][name];x0=max(0,round(cx-dx)-12);y0=max(0,round(cy-dy)-12)
            x1=min(frame.shape[1],round(cx-dx)+tw+13);y1=min(frame.shape[0],round(cy-dy)+th+13)
            if x1-x0<tw or y1-y0<th:return None
            yy,xx=np.indices((th,tw));radius=min(dx,dy,tw-dx,th-dy)-6
            inner=((xx-dx)**2+(yy-dy)**2<radius**2)
            disc=((xx-dx)**2+(yy-dy)**2<(radius+3)**2)
            reference=cv2.cvtColor(template,cv2.COLOR_BGR2GRAY)
            result=cv2.matchTemplate(cv2.cvtColor(frame[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY),reference,
                cv2.TM_CCOEFF_NORMED,mask=inner.astype(np.uint8)*255)
            result=np.nan_to_num(result,nan=-1.,posinf=-1.,neginf=-1.)
            found=None
            for _ in range(5):
                _,score,_,at=cv2.minMaxLoc(result)
                if score<.92:break
                ax,ay=at;patch=frame[y0+ay:y0+ay+th,x0+ax:x0+ax+tw]
                hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
                fraction=float((((hsv[:,:,0]>90)&(hsv[:,:,0]<145)&(hsv[:,:,1]>55)&(hsv[:,:,2]>45)&(hsv[:,:,2]<235))&disc).sum()/max(1,disc.sum()))
                expected=(template.min(2)>185)&inner;observed=(patch.min(2)>185)&inner;k=np.ones((3,3),np.uint8)
                precision=float((observed&(cv2.dilate(expected.astype(np.uint8),k)>0)).sum()/max(1,observed.sum()))
                recall=float((expected&(cv2.dilate(observed.astype(np.uint8),k)>0)).sum()/max(1,expected.sum()))
                if fraction>=.30 and min(precision,recall)>=.90:
                    found=(np.array([x0+ax+dx,y0+ay+dy],float),float(score),fraction,
                        float(cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)[0,0]));break
                result[max(0,ay-2):ay+3,max(0,ax-2):ax+3]=-1
            if found is None:return None
            points[name],shapes[name],blue[name],scores[name]=found
        if np.mean(list(shapes.values()))<.94:return None
        limit=10 if hint.get('source')=='predicted_scale' else (20 if hint.get('source')=='measured_before_duplicate' else 6)
        if any(np.linalg.norm(points[k]-hint['handles'][k])>limit for k in names):return None
        tl,tr,bl,br=[points[k] for k in names];u=(tr-tl+br-bl)/2;v=(bl-tl+br-tr)/2;ow=np.linalg.norm(u);oh=np.linalg.norm(v)
        if min(ow,oh)<40 or np.linalg.norm(tl+br-tr-bl)>4 or abs(float(u@v))/(ow*oh)>.03:return None
        return {'center':((tl+tr+bl+br)/4).tolist(),'angle':math.degrees(math.atan2(-u[1],u[0])),
            'outer_width':float(ow),'outer_height':float(oh),'handles':{k:p.tolist() for k,p in points.items()},
            'scores':scores,'glyph_shape_scores':shapes,'glyph_blue_fraction':blue,'glyph_shape_verified':True,
            'glyph_only_complete':True,'inferred_handles':[],'inferred_handle':None,
            'evidence':'four independently observed white glyphs and blue discs; measured rectangle'}

    def glyph_identity(self,frame,name,point):
        """Verify one button by its white glyph and blue disc.

        Only for corners where the translucent disc mixes enough artwork behind
        it that the full-colour template score is diluted. The glyph, the disc
        colour and its geometry are still observed at the measured point; this
        never invents a button at a planned location.
        """
        template,item=self.templates[name];dx,dy=item['center_offset'];th,tw=template.shape[:2]
        cx,cy=point;x,y=round(cx-dx),round(cy-dy)
        if x<0 or y<0 or x+tw>frame.shape[1] or y+th>frame.shape[0]:return None
        patch=frame[y:y+th,x:x+tw]
        yy,xx=np.indices((th,tw));radius=min(dx,dy,tw-dx,th-dy)-6
        inner=((xx-dx)**2+(yy-dy)**2<radius**2);disc=((xx-dx)**2+(yy-dy)**2<(radius+3)**2)
        gray=float(cv2.matchTemplate(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(template,cv2.COLOR_BGR2GRAY),cv2.TM_CCOEFF_NORMED,mask=inner.astype(np.uint8)*255)[0,0])
        if not math.isfinite(gray) or gray<.92:return None
        hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
        blue=float((((hsv[:,:,0]>90)&(hsv[:,:,0]<145)&(hsv[:,:,1]>55)&(hsv[:,:,2]>45)&(hsv[:,:,2]<235))&disc).sum()/max(1,disc.sum()))
        if blue<.30:return None
        expected=(template.min(2)>185)&inner;observed=(patch.min(2)>185)&inner;k=np.ones((3,3),np.uint8)
        precision=float((observed&(cv2.dilate(expected.astype(np.uint8),k)>0)).sum()/max(1,observed.sum()))
        recall=float((expected&(cv2.dilate(observed.astype(np.uint8),k)>0)).sum()/max(1,expected.sum()))
        if min(precision,recall)<.90:return None
        return {'gray_score':gray,'blue_fraction':blue,'glyph_precision':precision,'glyph_recall':recall}


    def joint_four_corners(self,frame,hint):
        """Four observed local icons can jointly prove a known rectangle.

        Two crisp glyphs plus two slightly weaker glyphs are acceptable only
        when every corner remains near the measured/predicted current gesture.
        No unseen corner is inferred and no global weak-icon search is used.
        """
        points={};scores={};glyphs={}
        for name,(template,item) in self.templates.items():
            cx,cy=hint['handles'][name];dx,dy=item['center_offset'];th,tw=template.shape[:2]
            x0,y0=max(0,round(cx-dx)-12),max(0,round(cy-dy)-12)
            x1,y1=min(frame.shape[1],round(cx-dx)+tw+13),min(660,frame.shape[0],round(cy-dy)+th+13)
            if x1-x0<tw or y1-y0<th:return None
            _,score,_,at=cv2.minMaxLoc(cv2.matchTemplate(frame[y0:y1,x0:x1],template,cv2.TM_CCOEFF_NORMED))
            point=np.array([x0+at[0]+dx,y0+at[1]+dy],float)
            if score<.82:
                # A translucent disc over artwork dilutes the colour score even
                # when the button is untouched. Accept this corner only with an
                # independently verified white glyph and blue disc.
                glyph=self.glyph_identity(frame,name,point)
                if glyph is None:return None
                glyphs[name]=glyph
            points[name]=point;scores[name]=float(score)
        crisp=sum(v>=.90 for v in scores.values())>=2
        shape_scores={}
        if not crisp:
            # Circle translucency mixes in the artwork behind each button.
            # Independently match just the white glyph and inner disc in gray;
            # require all four identities at the same observed coordinates.
            for name,(template,item) in self.templates.items():
                dx,dy=item['center_offset'];th,tw=template.shape[:2];cx,cy=points[name]
                x,y=round(cx-dx),round(cy-dy)
                if x<0 or y<0 or x+tw>frame.shape[1] or y+th>frame.shape[0]:return None
                yy,xx=np.indices((th,tw));radius=min(dx,dy,tw-dx,th-dy)-6
                mask=(((xx-dx)**2+(yy-dy)**2)<radius*radius).astype(np.uint8)*255
                value=float(cv2.matchTemplate(cv2.cvtColor(frame[y:y+th,x:x+tw],cv2.COLOR_BGR2GRAY),
                    cv2.cvtColor(template,cv2.COLOR_BGR2GRAY),cv2.TM_CCOEFF_NORMED,mask=mask)[0,0])
                if not math.isfinite(value) or value<.90:return None
                shape_scores[name]=value
            if np.mean(list(shape_scores.values()))<.925:return None
        if np.mean(list(scores.values()))<.88:return None
        limit=10 if hint.get('source')=='predicted_scale' else 5
        if any(np.linalg.norm(points[k]-hint['handles'][k])>limit for k in points):return None
        tl,tr,bl,br=[points[k] for k in ('duplicate','delete','scale','rotate')]
        u=(tr-tl+br-bl)/2;v=(bl-tl+br-tr)/2;ow=np.linalg.norm(u);oh=np.linalg.norm(v)
        if min(ow,oh)<40 or np.linalg.norm(tl+br-tr-bl)>3 or abs(float(u@v))/(ow*oh)>.03:return None
        if hint.get('source')=='predicted_scale' and np.linalg.norm((tl+tr+bl+br)/4-hint['center'])>2.5:return None
        return {'center':((tl+tr+bl+br)/4).tolist(),'angle':math.degrees(math.atan2(-u[1],u[0])),
            'outer_width':float(ow),'outer_height':float(oh),'handles':{k:v.tolist() for k,v in points.items()},
            'scores':scores,'glyph_shape_scores':shape_scores,'glyph_identity_corners':glyphs,'inferred_handles':[],'inferred_handle':None,
            'joint_confidence_fallback':True,'glyph_shape_verified':bool(shape_scores),
            'evidence':('four observed local icons, known rectangle and independently verified white glyphs' if shape_scores else
                        'four observed local icons jointly verified against known rectangle; two crisp glyphs')+
                       ('; diluted disc re-verified by glyph: '+','.join(sorted(glyphs)) if glyphs else '')}

    def partial_selection(self,frame,hint):
        """Read three visible corners after a known translation only.

        The hint comes from all four measured corners before that translation,
        never from the planned artwork. An obscured corner is reconstructed
        from the other three, checked against the predicted rectangle.
        """
        points={};scores={};missing=[]
        # A duplicated object is translated by about 13px on both axes in
        # this editor. The old 12px ROI could miss all three otherwise strong
        # visible icons when the fourth was clipped. Keep the rigid-translation
        # and <=20px total-shift checks below; widen only this known-copy ROI.
        radius=24 if hint.get('source')=='measured_before_duplicate' else 12
        for name,(template,item) in self.templates.items():
            cx,cy=hint['handles'][name];dx,dy=item['center_offset'];th,tw=template.shape[:2]
            x0,y0=max(0,round(cx-dx)-radius),max(0,round(cy-dy)-radius)
            x1,y1=min(1280,round(cx-dx)+tw+radius+1),min(660,round(cy-dy)+th+radius+1)
            if x1-x0<tw or y1-y0<th:missing.append(name);continue
            result=cv2.matchTemplate(frame[y0:y1,x0:x1],template,cv2.TM_CCOEFF_NORMED)
            _,score,_,at=cv2.minMaxLoc(result)
            if score<item.get('threshold',.86):missing.append(name);continue
            points[name]=np.array([x0+at[0]+dx,y0+at[1]+dy],float);scores[name]=float(score)
        predicted=hint.get('source','').startswith('predicted') or hint.get('source')=='expected_default_on_new_add'
        if not missing:mode='four observed corners near predicted ROI'
        elif len(missing)==2 and hint.get('source')=='measured_before_translation':
            shifts=[v-np.array(hint['handles'][k]) for k,v in points.items()]
            shift=np.mean(shifts,axis=0)
            if max(np.linalg.norm(v-shift) for v in shifts)>1.5 or np.linalg.norm(shift)>5:return None
            for name in missing:points[name]=np.array(hint['handles'][name])+shift
            mode='two observed corners; only translation re-read, prior size/angle retained'
        elif len(missing)==1:
            # Opposite corners have equal sums in a parallelogram.
            signs={'duplicate':1,'rotate':1,'delete':-1,'scale':-1};name=missing[0]
            points[name]=-sum(signs[k]*v for k,v in points.items())/signs[name]
            mode='three observed corners after checkpointed translation'
            if predicted:
                # Three actual corners already determine the fourth. After a
                # scale/rotation also require independent weaker icon evidence
                # at that reconstructed point, not just the predicted location.
                template,item=self.templates[name];cx,cy=points[name];dx,dy=item['center_offset'];th,tw=template.shape[:2]
                a,b=round(cx-dx)-2,round(cy-dy)-2;c,d=a+tw+5,b+th+5
                if a<0 or b<0 or c>1280 or d>660:
                    mode='three observed corners; fourth clipped by editor bounds after measured transform'
                else:
                    weak=cv2.matchTemplate(frame[b:d,a:c],template,cv2.TM_CCOEFF_NORMED)
                    if float(weak.max())<.80:return None
                    mode='three observed corners plus weaker fourth icon after measured transform'
        elif len(missing)==2:
            # Two corners on one edge are enough when the material aspect is fixed:
            # the opposite edge is the measured edge shifted by the calibrated
            # height. Nothing is invented at an arbitrary place, the reconstructed
            # rectangle still has to pass the same checks below, and the caller
            # verifies the final pose and the artwork itself.
            return self.two_icon_reconstruction(hint,{k:[(v,scores[k])] for k,v in points.items()})
        else:return None
        if hint.get('source')=='measured_before_duplicate':
            observed=[k for k in points if k not in missing]
            if len(observed)<3:return None
            shifts=[points[k]-np.array(hint['handles'][k]) for k in observed];shift=np.mean(shifts,axis=0)
            if np.linalg.norm(shift)>20 or max(np.linalg.norm(v-shift) for v in shifts)>1.5:return None
            mode='observed copy translation; prior rectangle and three or more icons agree'
        elif any(np.linalg.norm(points[k]-hint['handles'][k])>(10 if hint.get('source')=='predicted_scale' else 5) for k in points):return None
        tl,tr,bl,br=[points[k] for k in ('duplicate','delete','scale','rotate')]
        u=tr-tl;v=bl-tl;ow=np.linalg.norm(u);oh=np.linalg.norm(v)
        if min(ow,oh)<40 or abs(float(u@v))/(ow*oh)>.05:return None
        return {'center':((tl+tr+bl+br)/4).tolist(),'angle':math.degrees(math.atan2(-u[1],u[0])),
                'outer_width':float(ow),'outer_height':float(oh),
                'handles':{k:v.tolist() for k,v in points.items()},'scores':scores,
                'inferred_handle':missing[0] if len(missing)==1 else None,'inferred_handles':missing,'evidence':mode}

    def is_blank(self,frame):
        x,y,w,h=self.profile['canvas'];crop=frame[y+8:y+h-8,x+8:x+w-8]
        if float(np.mean(crop.min(axis=2)>247))<=.9995:return False
        white=(frame.min(axis=2)>247).astype(np.uint8)
        _,_,stats,_=cv2.connectedComponentsWithStats(white,8)
        return any(abs(int(a)-x)<=3 and abs(int(b)-y)<=3 and abs(int(c)-w)<=3 and abs(int(d)-h)<=3
                   for a,b,c,d,area in stats[1:] if area>w*h*.9)

    def normalized_center(self,selection):
        x,y,w,h=self.profile['canvas'];cx,cy=selection['center'];return [(cx-x)/w,(cy-y)/h]


def refine_subpixel_art(asset,angle,observed,base,allowed,left,top,u,v,initial):
    """Refine an integer sprite fit with fractional width, height and centre.

    The editor renders the source texture at a fractional on-screen rectangle;
    width and height are not guaranteed to follow one rounded aspect. Integer
    resizing plus uniform scaling leaves sharp edges half a pixel off and can
    reject correct high-detail art. Search independent fractional width/height
    and centre with the SAME allowed/salient RMSE definition and threshold.
    """
    rgba=asset.rgba;sh,sw=rgba.shape[:2]
    premult=rgba.copy();premult[:,:,:3]*=premult[:,:,3:4]
    crop_h,crop_w=observed.shape[:2]
    center0=np.array(initial['center'],float)
    def evaluate(width,height,dx,dy):
        center=center0+np.array([dx,dy],float);sx=float(width)/sw;sy=float(height)/sh
        matrix=np.array([
            [sx*u[0],sy*v[0],center[0]-left-(sx*u[0]*sw/2+sy*v[0]*sh/2)],
            [sx*u[1],sy*v[1],center[1]-top -(sx*u[1]*sw/2+sy*v[1]*sh/2)]],np.float32)
        warped=cv2.warpAffine(premult,matrix,(crop_w,crop_h),flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
        alpha=warped[:,:,3];predicted=warped[:,:,:3]+base*(1-alpha[:,:,None])
        error=float(np.mean((predicted[allowed]-observed[allowed])**2))
        return error,predicted,center
    coarse=float(initial['width_pixels']);nominal_height=coarse*sh/sw
    best_loss=float('inf');best_width=coarse;best_height=nominal_height;best_dx=best_dy=0.0
    def scan(heights,widths,dxs,dys):
        nonlocal best_loss,best_width,best_height,best_dx,best_dy
        for height in heights:
            for width in widths:
                for dx in dxs:
                    for dy in dys:
                        error,_,_=evaluate(width,float(height),float(dx),float(dy))
                        if error<best_loss:
                            best_loss=error;best_width=float(width);best_height=float(height)
                            best_dx=float(dx);best_dy=float(dy)
    scan(np.arange(nominal_height-2.5,nominal_height+2.501,.25),[coarse],[0.],[0.])
    scan([best_height],np.arange(coarse-1.5,coarse+1.501,.5),
         np.arange(-.75,.751,.25),np.arange(-.75,.751,.25))
    scan([best_height],np.arange(best_width-.25,best_width+.251,.05),
         np.arange(best_dx-.15,best_dx+.151,.05),
         np.arange(best_dy-.15,best_dy+.151,.05))
    width_now,dx_now=best_width,best_dx
    dy_center=best_dy
    scan(np.arange(nominal_height-2.5,nominal_height+2.501,.1),[width_now],
         [dx_now],np.arange(dy_center-.5,dy_center+.501,.1))
    height_now,dy_now=best_height,best_dy
    scan([height_now],np.arange(width_now-.25,width_now+.251,.05),
         np.arange(dx_now-.1,dx_now+.101,.05),[dy_now])
    scan([best_height],[best_width],[best_dx],np.arange(best_dy-.1,best_dy+.101,.025))
    error,predicted,center=evaluate(best_width,best_height,best_dx,best_dy)
    salient=allowed&((np.max(np.abs(observed-base),axis=2)>.06)|(np.max(np.abs(predicted-base),axis=2)>.06))
    if salient.any():
        rmse=float(np.sqrt(np.mean((predicted[salient]-observed[salient])**2))*255)
        blurred_predicted=cv2.GaussianBlur(predicted,(0,0),.5);blurred_observed=cv2.GaussianBlur(observed,(0,0),.5)
        lowpass=float(np.sqrt(np.mean((blurred_predicted[salient]-blurred_observed[salient])**2))*255)
    else:rmse=float('nan');lowpass=float('nan')
    return {'width_pixels':round(best_width,3),'height_pixels':round(best_height,3),
            'center':[round(float(center[0]),3),round(float(center[1]),3)],
            'rmse':rmse,'lowpass_rmse':lowpass,'full_rmse':float(np.sqrt(error)*255),'subpixel_refined':True}


def fit_visible_art(frame,asset,selection,canvas,max_rmse=40,underlay=None,subpixel=False):
    """Fit original art at the UI pivot, including antialiasing and alpha padding.

    The immutable underlying screenshot can be supplied when earlier layers
    overlap the staging area. Width is measured, never inferred from filename.
    With subpixel=True, refine the integer fit by fractional source warping
    while keeping the same strict RMSE threshold.
    """
    from collage.render import Renderer
    x,y,w,h=canvas;renderer=Renderer({asset.key:asset},1280,720)
    center=np.array(selection['center']);angle=selection['angle']
    u=rotate_vector((1,0),angle);v=rotate_vector((0,1),angle)
    tl=np.min(np.array(list(selection['handles'].values())),axis=0)
    br=np.max(np.array(list(selection['handles'].values())),axis=0)
    left,top=max(x,int(tl[0])),max(y,int(tl[1]));right,bottom=min(x+w,int(br[0])+1),min(y+h,int(br[1])+1)
    observed=frame[top:bottom,left:right,::-1].astype(np.float32)/255
    base=np.ones_like(observed) if underlay is None else underlay[top:bottom,left:right,::-1].astype(np.float32)/255
    yy,xx=np.indices(observed.shape[:2]);local=np.stack([xx+left-center[0],yy+top-center[1]],axis=2)
    allowed=(np.abs(local@u)<selection['outer_width']/2-21)&(np.abs(local@v)<selection['outer_height']/2-21)
    if allowed.sum()<8:raise RuntimeError('Selection too small to measure')
    best=None
    def evaluate(width):
        nonlocal best
        sprite=renderer.sprite(asset.key,int(width),round(angle,2));sh,sw=sprite.shape[:2]
        if sh>observed.shape[0] or sw>observed.shape[1]:return
        alpha=sprite[:,:,3];mask=(alpha>.08).astype(np.uint8)
        if mask.sum()<8:return
        template=(sprite[:,:,:3]+1-alpha[:,:,None]).astype(np.float32)
        scores=cv2.matchTemplate(observed,template,cv2.TM_SQDIFF,mask=mask)
        yy,xx=np.indices(scores.shape)
        distance=max(8,selection['outer_width']*.07)
        valid=(abs(xx+left+sw/2-center[0])<=distance)&(abs(yy+top+sh/2-center[1])<=distance)
        if not valid.any():return
        iy,ix=np.unravel_index(np.argmin(np.where(valid,scores,np.inf)),scores.shape)
        predicted=base.copy();region=predicted[iy:iy+sh,ix:ix+sw]
        region[:]=sprite[:,:,:3]+region*(1-alpha[:,:,None])
        error=float(np.mean((predicted[allowed]-observed[allowed])**2))
        if best is None or error<best['_loss']:
            salient=allowed&((np.max(np.abs(observed-base),axis=2)>.06)|(np.max(np.abs(predicted-base),axis=2)>.06))
            rmse=float(np.sqrt(np.mean((predicted[salient]-observed[salient])**2))*255)
            best={'width_pixels':int(width),'center':[left+int(ix)+sw/2,top+int(iy)+sh/2],'rmse':rmse,'_loss':error}
    limit=min(650,int(max(selection['outer_width'],selection['outer_height'])*1.3))
    for width in range(12,limit+1,3):evaluate(width)
    if best:
        near=best['width_pixels']
        for width in range(max(8,near-4),near+5):evaluate(width)
    if best and subpixel:
        best=refine_subpixel_art(asset,angle,observed,base,allowed,left,top,u,v,best)
    if best is None or not math.isfinite(best['rmse']) or best['rmse']>max_rmse:raise RuntimeError(f'Selected art could not be matched reliably: {best}')
    best.pop('_loss',None)
    return best
