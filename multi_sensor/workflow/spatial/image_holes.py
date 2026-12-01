"""Direct raw-image hole-boundary measurements, independent of lidar extrinsics."""
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from .common import Geometry, PERMUTATIONS, apply, read, save

def raw_to_board(c, cam, T, uv):
    K, D, _, model = c.INTR[cam]
    pts = np.asarray(uv, float).reshape(-1, 1, 2)
    if model in ['fisheye', 'equidistant']:
        norm = cv2.fisheye.undistortPoints(pts, K, D).reshape(-1, 2)
    elif hasattr(cv2, 'undistortPointsIter'):
        norm = cv2.undistortPointsIter(pts, K, D, None, None,
                                      (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-12)).reshape(-1, 2)
    else:
        norm = cv2.undistortPoints(pts, K, D).reshape(-1, 2)
    ray = np.c_[norm, np.ones(len(norm))]
    normal, origin = T[:3, 2], T[:3, 3]
    depth = (normal @ origin) / (ray @ normal)
    xyz = depth[:, None] * ray
    return (xyz-origin) @ T[:3, :3]

def fit_circle(xy, options):
    A = np.c_[2*xy, np.ones(len(xy))]
    a = np.linalg.lstsq(A, np.sum(xy*xy, axis=1), rcond=None)[0]
    center = a[:2]
    radius = np.sqrt(max(float(a[2]+center@center), 0.))
    opt = least_squares(lambda v: np.linalg.norm(xy-v[:2], axis=1)-v[2],
                        np.r_[center, radius], loss='soft_l1', f_scale=options['image_circle_robust_scale_m'], max_nfev=80)
    delta = xy-opt.x[:2]
    residual = np.linalg.norm(delta, axis=1)-opt.x[2]
    bins = np.floor((np.arctan2(delta[:, 1], delta[:, 0])+np.pi)/(2*np.pi)*24).astype(int)%24
    return opt.x, residual, len(np.unique(bins))/24

def detect_hole(c, image, cam, T, hole, index, options):
    angles = np.linspace(0, 2*np.pi, 128, endpoint=False)
    # .18m accommodates both nominal .12m and suspected .15m radius.
    boundary = hole + np.c_[options['image_hole_search_radius_m']*np.cos(angles), options['image_hole_search_radius_m']*np.sin(angles), np.zeros(len(angles))]
    uv = c.project(cam, c.apply(T, boundary))
    nominal_px = c.project(cam, c.apply(T, hole[None]))[0]
    lo = np.maximum(np.floor(uv.min(0)-4).astype(int), 0)
    hi = np.minimum(np.ceil(uv.max(0)+5).astype(int), image.shape[1::-1])
    patch = image[lo[1]:hi[1], lo[0]:hi[0]]
    base = {'index': index, 'nominal_board_center_m': hole.tolist(),
            'aruco_inferred_center_px': nominal_px.tolist(), 'roi_xyxy': [*lo.tolist(), *hi.tolist()]}
    if patch.size < 100:
        return dict(base, accepted=False, reason='ROI outside image')
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), .7), 35, 95)
    contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for contour in contours:
        if len(contour) < 40:
            continue
        raw = contour[:, 0, :].astype(float)+lo
        board = raw_to_board(c, cam, T, raw)[:, :2]
        fitted, residual, coverage = fit_circle(board, options)
        center, radius = fitted[:2], float(fitted[2])
        offset = np.linalg.norm(center-hole[:2])
        rms = float(np.sqrt(np.mean(residual**2)))
        # Acceptance uses only image boundary geometry, never calibration output.
        if not (options['image_hole_radius_range_m'][0] < radius < options['image_hole_radius_range_m'][1] and offset < options['image_hole_center_gate_m'] and coverage >= options['image_hole_min_coverage'] and rms < options['image_hole_max_boundary_rms_m']):
            continue
        ellipse = cv2.fitEllipse(raw.astype(np.float32).reshape(-1, 1, 2))
        # Largest coverage and lowest residual select the edge. Centre offset
        # only rejects wrong features above; it is not a fit objective.
        score = rms + (1-coverage)*.003
        candidates.append((score, raw, center, radius, residual, coverage, ellipse, 'continuous_raw_contour'))
    if not candidates:
        # Background lines can join the rim and prevent a closed contour.
        # Hough supplies a free centre/radius image seed; retain only original
        # Canny pixels close to that boundary, then refit on the board plane.
        search=options['image_hole_search_radius_m']; step=2*search/360
        xx, yy = np.meshgrid(np.linspace(hole[0]-search,hole[0]+search,361),
                             np.linspace(hole[1]-search,hole[1]+search,361))
        obj = np.c_[xx.ravel(), yy.ravel(), np.zeros(xx.size)]
        mapped = c.project(cam, c.apply(T,obj)).reshape(361,361,2).astype(np.float32)
        rectified = cv2.remap(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY), mapped[:,:,0],mapped[:,:,1],cv2.INTER_LINEAR)
        circles = cv2.HoughCircles(cv2.GaussianBlur(rectified,(5,5),1),cv2.HOUGH_GRADIENT,1,100,
                                  param1=90,param2=25,minRadius=int(options['image_hole_radius_range_m'][0]/step),maxRadius=int(options['image_hole_radius_range_m'][1]/step))
        ey, ex = np.nonzero(edge)
        raw_all = np.c_[ex,ey].astype(float)+lo
        xy_all = raw_to_board(c, cam, T, raw_all)[:,:2]
        if circles is not None:
            for seed in circles[0]:
                seed_center = hole[:2]+(seed[:2]-180)*step
                if np.linalg.norm(seed_center-hole[:2])>options['image_hole_center_gate_m']:
                    continue
                seed_radius = seed[2]*step
                mask = np.abs(np.linalg.norm(xy_all-seed_center,axis=1)-seed_radius)<.007
                if np.sum(mask)<40:
                    continue
                raw, xy = raw_all[mask], xy_all[mask]
                fitted, residual, coverage = fit_circle(xy, options)
                # Trim incidental background edges once, preserving rim arcs.
                mask2 = np.abs(residual)<.004
                raw, xy = raw[mask2], xy[mask2]
                if len(raw)<40:
                    continue
                fitted, residual, coverage = fit_circle(xy, options)
                center, radius = fitted[:2],float(fitted[2])
                rms = float(np.sqrt(np.mean(residual**2)))
                if not (options['image_hole_radius_range_m'][0]<radius<options['image_hole_radius_range_m'][1] and np.linalg.norm(center-hole[:2])<options['image_hole_center_gate_m'] and coverage>=options['image_hole_min_coverage'] and rms<options['image_hole_max_boundary_rms_m']):
                    continue
                ellipse = cv2.fitEllipse(raw.astype(np.float32).reshape(-1,1,2))
                score = rms+(1-coverage)*.003
                candidates.append((score,raw,center,radius,residual,coverage,ellipse,'raw_edge_arcs_with_image_hough_seed'))
    if not candidates:
        return dict(base, accepted=False, reason='no contour passes radius/centre/coverage/residual gates',
                    raw_contour_count=len(contours))
    _, raw, center, radius, residual, coverage, ellipse, method = min(candidates, key=lambda v: v[0])
    obj = np.r_[center, 0.]
    camera_center = c.apply(T, obj[None])[0]
    pixel = c.project(cam, camera_center[None])[0]
    return dict(base, accepted=True, pixel=pixel.tolist(), camera_center=camera_center.tolist(),
                board_center_m=obj.tolist(), radius_m=radius, boundary_selection=method,
                boundary_rms_mm=float(np.sqrt(np.mean(residual**2))*1000),
                boundary_p95_mm=float(np.percentile(np.abs(residual), 95)*1000),
                angular_coverage_fraction=coverage, contour_point_count=len(raw),
                raw_ellipse={'center_px':list(ellipse[0]), 'diameters_px':list(ellipse[1]), 'angle_deg':float(ellipse[2])},
                raw_contour_px=raw.tolist(), candidate_count=len(candidates))

def measured_summary(records):
    out = []
    for group in sorted({r['group'] for r in records}):
        rows = [r for r in records if r['group']==group]
        found = [d for r in rows for d in r['detections'] if d['accepted']]
        radii = np.array([d['radius_m'] for d in found])
        dimensions = []
        for r in rows:
            ds = r['detections']
            pairs = [('width_bottom_m', 0, 1), ('width_top_m', 2, 3),
                     ('height_left_m', 0, 2), ('height_right_m', 1, 3)]
            for label, i, j in pairs:
                if ds[i]['accepted'] and ds[j]['accepted']:
                    dimensions.append({'scene':r['scene'], 'dimension':label,
                                       'distance_m':float(np.linalg.norm(np.array(ds[i]['board_center_m'])-ds[j]['board_center_m']))})
        out.append({'group':group, 'scenes':len(rows), 'detected_holes':len(found), 'possible_holes':4*len(rows),
                    'radius_median_m':float(np.median(radii)) if len(radii) else None,
                    'radius_min_max_m':[float(radii.min()), float(radii.max())] if len(radii) else None,
                    'radii_by_scene':[{'scene':r['scene'], 'radii_m':[d.get('radius_m') for d in r['detections']]} for r in rows],
                    'center_spacings':dimensions})
    return out


def extract(project, evidence, options, progress, cancel_check):
    geometry = Geometry(project)
    records = []
    for scene in read(Path(evidence)/'target_observations.json')['scenes']:
        cancel_check()
        image = cv2.imread(str(Path(evidence)/scene['image_file']))
        if image is None:
            raise ValueError('Missing raw target image: ' + scene['image_file'])
        camera = scene['primary']
        T = np.array(scene['observations'][camera]['T_camera_board'])
        detections = [detect_hole(geometry, image, camera, T, hole, index, options)
                      for index, hole in enumerate(geometry.hole_objects())]
        records.append({'scene': scene['id'], 'bag': scene['bag'], 'group': scene['lidar'],
                        'camera': camera, 'detections': detections})
        progress('direct image holes %s: %d/4' % (scene['id'], sum(row['accepted'] for row in detections)))
    result = {'method': 'raw Canny boundaries mapped by marker-only board PnP; free circle center and radius',
              'lidar_transform_used_for_detection': False, 'records': records,
              'measured_geometry_summary': measured_summary(records)}
    save(Path(evidence)/'image_holes/observations.json', result)
    return result


def evaluate(project, evidence, options, progress, cancel_check):
    geometry = Geometry(project)
    measured = read(Path(evidence)/'image_holes/observations.json')
    scenes = {scene['id']: scene for scene in read(Path(evidence)/'target_observations.json')['scenes']}
    solutions = read(Path(evidence)/'lidar_camera_solution.json')
    rows = []
    for record in measured['records']:
        cancel_check()
        scene = scenes[record['scene']]
        camera = record['camera']
        solution = solutions[scene['lidar']+'__'+camera]
        models = [('full_fit', np.array(solution['T_camera_input'][camera]))]
        for fold in solution.get('leave_one_bag_out', []):
            if fold['held_out_bag'] == scene['bag']:
                models.append(('held_out_bag', np.array(fold['T_camera_input'][camera])))
        lidar = np.array(scene['lidar_holes']['centers_input'])
        nominal = apply(np.array(scene['observations'][camera]['T_camera_board']), geometry.hole_objects())
        order = min(PERMUTATIONS, key=lambda order: np.sum((apply(models[0][1], lidar[list(order)])-nominal)**2))
        for label, T in models:
            predicted = geometry.project(camera, apply(T, lidar[list(order)]))
            errors, details = [], []
            for index, detection in enumerate(record['detections']):
                if not detection['accepted']:
                    continue
                error = float(np.linalg.norm(predicted[index]-detection['pixel']))
                errors.append(error)
                details.append({'index': index, 'lidar_projected_px': predicted[index].tolist(),
                                'direct_image_px': detection['pixel'], 'error_px': error})
            rows.append({'scene': scene['id'], 'bag': scene['bag'], 'group': scene['lidar'], 'camera': camera,
                         'model': label, 'direct_image_errors_px': errors, 'detected_count': len(errors), 'details': details})
    summaries = []
    for lidar, camera in sorted({(row['group'], row['camera']) for row in rows}):
        for model in ['full_fit', 'held_out_bag']:
            selected = [row for row in rows if (row['group'], row['camera'], row['model']) == (lidar, camera, model)]
            error = np.array([value for row in selected for value in row['direct_image_errors_px']])
            if len(error):
                summaries.append({'group': lidar, 'camera': camera, 'model': model, 'scenes': len(selected),
                    'direct_hole_count': len(error), 'direct_image_rms_px': float(np.sqrt(np.mean(error**2))),
                    'direct_image_median_px': float(np.median(error)), 'direct_image_p95_px': float(np.percentile(error, 95))})
    result = {'summary': summaries, 'records': rows,
              'limitations': 'Different measurements from the same static recordings; not an independent new recording. Discrete correspondence uses the full-fit solution.'}
    save(Path(evidence)/'image_holes/reprojection_validation.json', result)
    return result
