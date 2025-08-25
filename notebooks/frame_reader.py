import numpy as np
import subprocess as sp
import ffmpeg
from configure_logging import logger
import time
from threading import Lock
import os

class FFmpegFrameReader:
    def __init__(self, input_path, target_size, fps=15, buffer_size=10):
        self.input_path = input_path
        self.target_fps = fps
        self.frame_interval = 1.0 / fps
        self.last_read_time = time.time()
        self.width, self.height = target_size
        self.lock = Lock()
        self.process = None
        self.is_rtsp = input_path.lower().startswith('rtsp://')
        self._initialize()

    def _initialize(self):
        try:
            probe = ffmpeg.probe(self.input_path)
            video_info = next(s for s in probe['streams'] if s['codec_type'] == 'video')
            
            command = [
                'ffmpeg',
                '-hide_banner',
                '-loglevel', 'error'
            ]

            # Add source-specific parameters
            if self.is_rtsp:
                command.extend([
                    '-rtsp_transport', 'tcp',
                    '-nostdin'
                ])
            else:
                command.extend([
                    '-re',  # Read at native frame rate for video files
                ])

            # Common parameters
            command.extend([
                '-i', self.input_path,
                '-vf', f'scale={self.width}:{self.height}',
                '-r', str(self.target_fps),
                '-f', 'image2pipe',
                '-pix_fmt', 'bgr24',
                '-vcodec', 'rawvideo',
                '-'
            ])

            self.process = sp.Popen(command, stdout=sp.PIPE, bufsize=10**8)
            logger.info(f"FFmpeg initialized for {'RTSP stream' if self.is_rtsp else 'video file'}: {self.input_path}")
            
        except Exception as e:
            logger.error(f"Failed to initialize FFmpeg: {str(e)}")
            self.cleanup()
            raise

    def read(self):
        with self.lock:
            try:
                current_time = time.time()
                time_diff = current_time - self.last_read_time
                
                # Apply frame rate control only for RTSP streams
                if self.is_rtsp and time_diff < self.frame_interval:
                    time.sleep(self.frame_interval - time_diff)

                frame_size = self.width * self.height * 3
                raw_frame = self.process.stdout.read(frame_size)
                
                if not raw_frame or len(raw_frame) != frame_size:
                    logger.warning("End of stream or incomplete frame")
                    return False, None
                
                frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape(self.height, self.width, 3)
                self.last_read_time = time.time()
                return True, frame
                
            except Exception as e:
                logger.error(f"Error reading frame: {str(e)}")
                return False, None

    def cleanup(self):
        if self.process:
            try:
                self.process.stdout.close()
                self.process.terminate()
                self.process.wait(timeout=1)
            except:
                self.process.kill()
            finally:
                self.process = None

    def __del__(self):
        self.cleanup()
