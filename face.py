import cv2 as cv
import sys
from ultralytics import YOLO

def auto_camera_index(max_index=3):
    """
    自动检测可用摄像头索引。
    :param max_index: 最大尝试索引数
    :return: 第一个可用摄像头索引，否则-1
    """
    for idx in range(max_index):
        cap = cv.VideoCapture(idx)
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None and frame.size != 0:
            return idx
    return -1

class YOLOv8Detector:
    """
    YOLOv8 检测器模块，封装 ultralytics YOLOv8 的加载与推理。
    """
    def __init__(self, model_path='yolov8n.pt'):
        self.model = YOLO(model_path)

    def detect(self, frame):
        """
        对输入帧进行目标检测，返回检测框、置信度和类别。
        :param frame: 输入的图像帧（BGR格式）
        :return: boxes: 检测框列表，每个元素为(x1, y1, x2, y2, conf, cls)
                 names: 类别名称字典
        """
        results = self.model(frame)
        boxes = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                boxes.append((x1, y1, x2, y2, conf, cls))
        return boxes, results[0].names

class CameraStream:
    """
    摄像头流模块，负责摄像头初始化、帧读取和资源释放。
    """
    def __init__(self, camera_index=None):
        self.camera_index = camera_index if camera_index is not None else auto_camera_index()
        if self.camera_index == -1:
            raise Exception("未检测到可用摄像头，请检查设备连接")
        self.cap = cv.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            raise Exception("无法打开摄像头，请检查设备连接或索引")

    def read(self):
        ret, frame = self.cap.read()
        return ret, frame

    def release(self):
        self.cap.release()

class DetectionApp:
    """
    检测应用主模块，负责窗口管理、检测流程和集成扩展。
    """
    def __init__(self, detector, camera_stream, window_name='YOLOv8 Detection'):
        self.detector = detector
        self.camera_stream = camera_stream
        self.window_name = window_name
        cv.namedWindow(self.window_name, cv.WINDOW_NORMAL)

    def draw_boxes(self, frame, boxes, names):
        """
        在帧上绘制检测框和标签。
        """
        for x1, y1, x2, y2, conf, cls in boxes:
            label = f"{names[cls]} {conf:.2f}"
            cv.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv.putText(frame, label, (x1, y1-10), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        return frame

    def run(self):
        """
        主循环：不断读取摄像头帧，进行目标检测，并显示结果。
        按 'q' 键或关闭窗口可退出。
        """
        try:
            while True:
                ret, frame = self.camera_stream.read()
                if not ret or frame is None or frame.size == 0:
                    print("获取帧失败")
                    break
                boxes, names = self.detector.detect(frame)
                frame = self.draw_boxes(frame, boxes, names)
                cv.imshow(self.window_name, frame)
                key = cv.waitKey(1) & 0xFF
                if key == ord('q') or cv.getWindowProperty(self.window_name, cv.WND_PROP_VISIBLE) < 1:
                    break
        except Exception as e:
            print(f"运行错误: {str(e)}")
        finally:
            self.camera_stream.release()
            cv.destroyAllWindows()

def main():
    print(f"Python版本: {sys.version.split()[0]}")
    print(f"OpenCV版本: {cv.__version__}")
    detector = YOLOv8Detector('yolov8n.pt')
    camera_stream = CameraStream()
    app = DetectionApp(detector, camera_stream)
    app.run()

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"程序错误: {str(e)}")
        sys.exit(1)
venv/
.venv/
models/
__pycache__/
*.pyc