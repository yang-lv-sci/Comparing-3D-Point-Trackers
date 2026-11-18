"""One local ADT sequence in an isolated CPU SDK process; never downloads data."""
import json
from pathlib import Path
import sys
import numpy as np


def main():
    request_path=Path(sys.argv[1]);request=json.loads(request_path.read_text())
    sys.path.insert(0,request['tapnet_source'])
    from tapnet.tapvid3d.annotation_generation import adt_utils,adt_v1v2_mappings
    from projectaria_tools.core import calibration
    original=adt_utils.ADTVideoProcessor
    recorded=[]
    rotation=calibration.rotate_camera_calib_cw90deg(calibration.get_linear_camera_calibration(512,512,280)).get_transform_device_camera().to_matrix()
    class RecordingProcessor(original):
        def extract_image_data(self,timestamps):
            values=super().extract_image_data(timestamps)
            valid_times=np.asarray(values[3],dtype=np.int64)
            raw=self.gt_provider.raw_data_provider_ptr()
            label=raw.get_label_from_stream_id(self.stream_id)
            device_camera=raw.get_device_calibration().get_camera_calib(label).get_transform_device_camera().to_matrix()
            camera_to_world=[];offsets=[];quality=[]
            for timestamp in valid_times:
                query=self.gt_provider.get_aria_3d_pose_by_timestamp_ns(int(timestamp))
                if not query.is_valid():raise RuntimeError('ADT GT pose missing at valid RGB timestamp')
                pose=query.data()
                camera_to_world.append(pose.transform_scene_device.to_matrix()@device_camera@rotation)
                offsets.append(query.dt_ns());quality.append(pose.quality_score)
            c2w=np.asarray(camera_to_world,dtype=np.float64)
            recorded.append({'timestamps_ns':valid_times,'camera_to_world':c2w,
                             'camera0_from_camera':np.linalg.inv(c2w[0])@c2w,
                             'pose_dt_ns':np.asarray(offsets,dtype=np.int64),'pose_quality':np.asarray(quality)})
            return values
    adt_utils.ADTVideoProcessor=RecordingProcessor
    # Existing local annotation fields are numeric. Do not enable arbitrary pickle
    # merely because the original generator's np.load call passed allow_pickle=True.
    original_load=np.load
    def numeric_load(*args,**kwargs):kwargs['allow_pickle']=False;return original_load(*args,**kwargs)
    adt_utils.np.load=numeric_load
    groups={}
    for path in sorted(Path(request['annotation_root']).glob('*.npz')):
        video,chunk=path.stem.rsplit('_',1)
        if adt_v1v2_mappings.ADT_MAPPINGS[video]==request['sequence']:
            groups.setdefault(video,[]).append(int(chunk))
    results=[]
    try:
        for video,chunks in groups.items():
            for chunk in sorted(chunks):
                name=f'{video}_{chunk}.npz';target=Path(request['output_root'])/name
                sidecar=Path(request['reference_root'])/name
                if target.is_file() and sidecar.is_file():
                    with original_load(target,allow_pickle=False) as d:
                        frames=len(d['images_jpeg_bytes'])
                else:
                    recorded.clear()
                    adt_utils.process_vid(request['adt_base'],request['annotation_root'],request['output_root'],video,[chunk])
                    if len(recorded)!=1:raise RuntimeError('Expected one matching SDK reference for one generated clip')
                    with original_load(target,allow_pickle=False) as d:
                        frames=len(d['images_jpeg_bytes'])
                        if d['tracks_XYZ'].shape[0]!=frames or len(recorded[0]['timestamps_ns'])!=frames:
                            raise RuntimeError('Generated ADT RGB/GT/reference frame mismatch')
                    np.savez(sidecar,**recorded[0],reference=np.asarray('OpenCV camera0; undistorted RGB then SDK CW90 calibration'),
                             source_sequence=np.asarray(request['sequence']),stream=np.asarray('214-1'),device=np.asarray(0))
                results.append({'sequence':request['sequence'],'clip':name,'frames':frames,'rgb_npz':str(target),'reference':str(sidecar)})
                print('Generated',name,'frames',frames,flush=True)
    finally:
        adt_utils.np.load=original_load
        adt_utils.ADTVideoProcessor=original
    (request_path.parent/'result.json').write_text(json.dumps({'clips':results},indent=2))


if __name__=='__main__':main()
