如何构建  深度学习YOLOv5/8/11的通用化可视化推理工具/支持摄像头RTSP/模型验证/深度学习检测工具  直接上传权重模型即可推理识别
@[toc]
以下文字及代码仅供参考学习使用。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bf9470c1944a4e1b913fab531e4351b6.png)
YOLO可视化推理工具/支持摄像头RTSP/模型验证/深度学习检测工具

零代码操作，一键加载模型，告警记录自动保存

## **预实现功能：**

**YOLO 可视化推理平台，目标检测模型验证工具**
高效、易用的目标检测模型验证工具，支持多种数据输入和实时推理

核心功能：
1. **多源输入支持**：可加载图片、视频、摄像头实时画面及RTSP流，满足不同场景下的模型验证需求。
2. **灵活模型管理**：支持上传和加载自定义训练好的YOLO模型（YOLOv5/8/11）
3. **可视化告警系统**：
- 实时显示检测结果（类别、置信度、坐标等），支持按类别过滤告警信息。
- 可保存告警图片/视频，自定义告警时长和生成间隔。
4. **内置查看器**：集成图片和视频查看器，无需额外工具即可快速验证结果。
5. **日志记录**：自动保存检测记录，支持分页查看和日志清空，便于回溯和分析。
6. **用户友好界面**：浅色/深色主题可选，操作简洁直观。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9eb59772848a4abead883ecafd58625f.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b828f901be3e46a8bbca159595ca86e6.png)
YOLO可视化推理平台，结合多种技术栈，从图形界面设计、视频流处理、模型推理等。代码示例，使用Python和相关库（如PyQt5、OpenCV、Ultralytics YOLO）构建这个系统。

### 1. 环境准备

确保安装了必要的库：
```bash
pip install PyQt5 opencv-python ultralytics numpy
```

### 2. 系统架构设计

#### 主要模块：
- **主界面**：包含菜单栏、状态栏、显示区域、告警面板、日志面板等。
- **模型管理**：支持上传和加载YOLO模型。
- **数据输入**：支持图片、视频、摄像头实时画面及RTSP流。
- **推理引擎**：基于Ultralytics YOLO进行目标检测。
- **告警系统**：实时显示检测结果，并保存告警记录。
- **日志记录**：自动保存检测记录，支持分页查看和日志清空。

### 3. 代码实现

#### 3.1 主界面设计（`main_window.py`）

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QVBoxLayout, QWidget, QLabel, QPushButton, QComboBox, QTableWidget, QTableWidgetItem, QTabWidget, QCheckBox, QLineEdit, QSpinBox, QSplitter
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer
import cv2
from ultralytics import YOLO

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO 可视化推理平台")
        self.setGeometry(100, 100, 1200, 800)

        # 创建主窗口布局
        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        self.setCentralWidget(main_widget)

        # 创建顶部工具栏
        self.create_toolbar()

        # 创建内容区域
        content_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(content_splitter)

        # 左侧显示区域
        self.display_label = QLabel()
        content_splitter.addWidget(self.display_label)

        # 右侧功能面板
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        content_splitter.addWidget(right_panel)

        # 模型管理面板
        self.model_tab = QTabWidget()
        right_layout.addWidget(self.model_tab)
        self.create_model_management_tab()

        # 告警面板
        self.alarm_tab = QTabWidget()
        right_layout.addWidget(self.alarm_tab)
        self.create_alarm_tab()

        # 日志面板
        self.log_tab = QTabWidget()
        right_layout.addWidget(self.log_tab)
        self.create_log_tab()

        # 初始化变量
        self.cap = None
        self.model = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

    def create_toolbar(self):
        toolbar = self.addToolBar("工具栏")

        # 打开图片按钮
        open_image_action = toolbar.addAction("打开图片")
        open_image_action.triggered.connect(self.open_image)

        # 打开视频按钮
        open_video_action = toolbar.addAction("打开视频")
        open_video_action.triggered.connect(self.open_video)

        # 打开摄像头按钮
        open_camera_action = toolbar.addAction("打开摄像头")
        open_camera_action.triggered.connect(self.open_camera)

        # 打开RTSP流按钮
        open_rtsp_action = toolbar.addAction("打开RTSP")
        open_rtsp_action.triggered.connect(self.open_rtsp)

        # 开始推理按钮
        start_inference_action = toolbar.addAction("开始推理")
        start_inference_action.triggered.connect(self.start_inference)

        # 停止推理按钮
        stop_inference_action = toolbar.addAction("停止推理")
        stop_inference_action.triggered.connect(self.stop_inference)

    def create_model_management_tab(self):
        model_tab = QWidget()
        model_layout = QVBoxLayout(model_tab)

        # YOLO版本选择
        yolo_version_label = QLabel("YOLO版本:")
        model_layout.addWidget(yolo_version_label)
        self.yolo_version_combo = QComboBox()
        self.yolo_version_combo.addItems(["YOLOv8"])
        model_layout.addWidget(self.yolo_version_combo)

        # 处理设备选择
        device_label = QLabel("处理设备:")
        model_layout.addWidget(device_label)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CPU", "GPU"])
        model_layout.addWidget(self.device_combo)

        # 模型列表
        model_list_label = QLabel("模型列表:")
        model_layout.addWidget(model_list_label)
        self.model_list = QTableWidget()
        self.model_list.setColumnCount(2)
        self.model_list.setHorizontalHeaderLabels(["模型名称", "版本"])
        model_layout.addWidget(self.model_list)

        # 上传模型按钮
        upload_model_button = QPushButton("上传模型")
        upload_model_button.clicked.connect(self.upload_model)
        model_layout.addWidget(upload_model_button)

        # 删除模型按钮
        delete_model_button = QPushButton("删除模型")
        delete_model_button.clicked.connect(self.delete_model)
        model_layout.addWidget(delete_model_button)

        self.model_tab.addTab(model_tab, "模型管理")

    def create_alarm_tab(self):
        alarm_tab = QWidget()
        alarm_layout = QVBoxLayout(alarm_tab)

        # 告警类别过滤
        alarm_filter_label = QLabel("告警类别过滤:")
        alarm_layout.addWidget(alarm_filter_label)
        self.alarm_filter_checkbox = QCheckBox("全选")
        self.alarm_filter_checkbox.stateChanged.connect(self.filter_alarms)
        alarm_layout.addWidget(self.alarm_filter_checkbox)

        # 告警设置
        alarm_settings_label = QLabel("告警设置:")
        alarm_layout.addWidget(alarm_settings_label)
        self.save_alarm_images_checkbox = QCheckBox("保存告警图片")
        alarm_layout.addWidget(self.save_alarm_images_checkbox)
        self.save_alarm_videos_checkbox = QCheckBox("保存告警视频")
        alarm_layout.addWidget(self.save_alarm_videos_checkbox)

        # 告警时长和生成间隔
        self.alarm_duration_spinbox = QSpinBox()
        self.alarm_duration_spinbox.setRange(1, 60)
        self.alarm_duration_spinbox.setValue(5)
        alarm_layout.addWidget(QLabel("告警视频时长(秒):"))
        alarm_layout.addWidget(self.alarm_duration_spinbox)

        self.alarm_interval_spinbox = QSpinBox()
        self.alarm_interval_spinbox.setRange(1, 60)
        self.alarm_interval_spinbox.setValue(10)
        alarm_layout.addWidget(QLabel("告警生成间隔(秒):"))
        alarm_layout.addWidget(self.alarm_interval_spinbox)

        # 告警记录表格
        self.alarm_table = QTableWidget()
        self.alarm_table.setColumnCount(5)
        self.alarm_table.setHorizontalHeaderLabels(["时间", "类别", "置信度", "坐标", "图片/视频"])
        alarm_layout.addWidget(self.alarm_table)

        self.alarm_tab.addTab(alarm_tab, "告警面板")

    def create_log_tab(self):
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)

        # 日志记录表格
        self.log_table = QTableWidget()
        self.log_table.setColumnCount(4)
        self.log_table.setHorizontalHeaderLabels(["时间", "类别", "置信度", "坐标"])
        log_layout.addWidget(self.log_table)

        self.log_tab.addTab(log_tab, "日志面板")

    def open_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "打开图片", "", "Images (*.png *.xpm *.jpg *.bmp *.gif)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.update_frame()

    def open_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "打开视频", "", "Videos (*.mp4 *.avi *.mkv)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.timer.start(30)

    def open_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)

    def open_rtsp(self):
        rtsp_url, ok = QInputDialog.getText(self, "打开RTSP流", "请输入RTSP地址:")
        if ok and rtsp_url:
            self.cap = cv2.VideoCapture(rtsp_url)
            self.timer.start(30)

    def start_inference(self):
        if self.cap is not None:
            self.timer.start(30)

    def stop_inference(self):
        self.timer.stop()

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            results = self.model(frame) if self.model else []
            annotated_frame = results[0].plot() if results else frame

            height, width, channel = annotated_frame.shape
            bytes_per_line = 3 * width
            q_img = QImage(annotated_frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            self.display_label.setPixmap(QPixmap.fromImage(q_img))

            # 更新告警记录和日志
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    label = result.names[int(box.cls[0])]
                    confidence = float(box.conf[0])
                    self.add_alarm_record(label, confidence, (x1, y1, x2, y2))
                    self.add_log_record(label, confidence, (x1, y1, x2, y2))

    def add_alarm_record(self, label, confidence, coords):
        row_count = self.alarm_table.rowCount()
        self.alarm_table.insertRow(row_count)
        self.alarm_table.setItem(row_count, 0, QTableWidgetItem("当前时间"))
        self.alarm_table.setItem(row_count, 1, QTableWidgetItem(label))
        self.alarm_table.setItem(row_count, 2, QTableWidgetItem(f"{confidence:.2f}"))
        self.alarm_table.setItem(row_count, 3, QTableWidgetItem(f"{coords}"))

    def add_log_record(self, label, confidence, coords):
        row_count = self.log_table.rowCount()
        self.log_table.insertRow(row_count)
        self.log_table.setItem(row_count, 0, QTableWidgetItem("当前时间"))
        self.log_table.setItem(row_count, 1, QTableWidgetItem(label))
        self.log_table.setItem(row_count, 2, QTableWidgetItem(f"{confidence:.2f}"))
        self.log_table.setItem(row_count, 3, QTableWidgetItem(f"{coords}"))

    def upload_model(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "上传模型", "", "Model Files (*.pt)")
        if file_path:
            self.model = YOLO(file_path)
            self.model_list.insertRow(0)
            self.model_list.setItem(0, 0, QTableWidgetItem(file_path))
            self.model_list.setItem(0, 1, QTableWidgetItem("YOLOv8"))

    def delete_model(self):
        selected_row = self.model_list.currentRow()
        if selected_row >= 0:
            self.model_list.removeRow(selected_row)
            self.model = None

    def filter_alarms(self):
        pass

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 4. 功能说明

- **多源输入支持**：通过工具栏中的按钮可以打开图片、视频、摄像头实时画面及RTSP流。
- **灵活模型管理**：可以通过“上传模型”按钮加载自定义训练好的YOLO模型，并在模型列表中显示。
- **可视化告警系统**：实时显示检测结果，并在告警记录表格中保存告警信息。
- **内置查看器**：集成图片和视频查看器，无需额外工具即可快速验证结果。
- **日志记录**：自动保存检测记录，并在日志面板中显示。

### 5. 进一步优化

- **告警图片/视频保存**：根据用户设置保存告警图片和视频。
- **告警类别过滤**：实现按类别过滤告警信息的功能。
- **主题切换**：增加浅色/深色主题切换功能。
- **性能优化**：对视频流处理和模型推理进行性能优化，提高实时性。



示例代码，实现YOLO可视化推理平台的核心功能。涵盖模型加载、数据输入处理、实时推理和结果展示等关键部分。

### 4. 完整代码实现

#### 4.1 `main_window.py`

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QVBoxLayout, QWidget, QLabel, QPushButton, QComboBox, QTableWidget, QTableWidgetItem, QTabWidget, QCheckBox, QLineEdit, QSpinBox, QSplitter
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer
import cv2
from ultralytics import YOLO

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO 可视化推理平台")
        self.setGeometry(100, 100, 1200, 800)

        # 创建主窗口布局
        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        self.setCentralWidget(main_widget)

        # 创建顶部工具栏
        self.create_toolbar()

        # 创建内容区域
        content_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(content_splitter)

        # 左侧显示区域
        self.display_label = QLabel()
        content_splitter.addWidget(self.display_label)

        # 右侧功能面板
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        content_splitter.addWidget(right_panel)

        # 模型管理面板
        self.model_tab = QTabWidget()
        right_layout.addWidget(self.model_tab)
        self.create_model_management_tab()

        # 告警面板
        self.alarm_tab = QTabWidget()
        right_layout.addWidget(self.alarm_tab)
        self.create_alarm_tab()

        # 日志面板
        self.log_tab = QTabWidget()
        right_layout.addWidget(self.log_tab)
        self.create_log_tab()

        # 初始化变量
        self.cap = None
        self.model = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

    def create_toolbar(self):
        toolbar = self.addToolBar("工具栏")

        # 打开图片按钮
        open_image_action = toolbar.addAction("打开图片")
        open_image_action.triggered.connect(self.open_image)

        # 打开视频按钮
        open_video_action = toolbar.addAction("打开视频")
        open_video_action.triggered.connect(self.open_video)

        # 打开摄像头按钮
        open_camera_action = toolbar.addAction("打开摄像头")
        open_camera_action.triggered.connect(self.open_camera)

        # 打开RTSP流按钮
        open_rtsp_action = toolbar.addAction("打开RTSP")
        open_rtsp_action.triggered.connect(self.open_rtsp)

        # 开始推理按钮
        start_inference_action = toolbar.addAction("开始推理")
        start_inference_action.triggered.connect(self.start_inference)

        # 停止推理按钮
        stop_inference_action = toolbar.addAction("停止推理")
        stop_inference_action.triggered.connect(self.stop_inference)

    def create_model_management_tab(self):
        model_tab = QWidget()
        model_layout = QVBoxLayout(model_tab)

        # YOLO版本选择
        yolo_version_label = QLabel("YOLO版本:")
        model_layout.addWidget(yolo_version_label)
        self.yolo_version_combo = QComboBox()
        self.yolo_version_combo.addItems(["YOLOv8"])
        model_layout.addWidget(self.yolo_version_combo)

        # 处理设备选择
        device_label = QLabel("处理设备:")
        model_layout.addWidget(device_label)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CPU", "GPU"])
        model_layout.addWidget(self.device_combo)

        # 模型列表
        model_list_label = QLabel("模型列表:")
        model_layout.addWidget(model_list_label)
        self.model_list = QTableWidget()
        self.model_list.setColumnCount(2)
        self.model_list.setHorizontalHeaderLabels(["模型名称", "版本"])
        model_layout.addWidget(self.model_list)

        # 上传模型按钮
        upload_model_button = QPushButton("上传模型")
        upload_model_button.clicked.connect(self.upload_model)
        model_layout.addWidget(upload_model_button)

        # 删除模型按钮
        delete_model_button = QPushButton("删除模型")
        delete_model_button.clicked.connect(self.delete_model)
        model_layout.addWidget(delete_model_button)

        self.model_tab.addTab(model_tab, "模型管理")

    def create_alarm_tab(self):
        alarm_tab = QWidget()
        alarm_layout = QVBoxLayout(alarm_tab)

        # 告警类别过滤
        alarm_filter_label = QLabel("告警类别过滤:")
        alarm_layout.addWidget(alarm_filter_label)
        self.alarm_filter_checkbox = QCheckBox("全选")
        self.alarm_filter_checkbox.stateChanged.connect(self.filter_alarms)
        alarm_layout.addWidget(self.alarm_filter_checkbox)

        # 告警设置
        alarm_settings_label = QLabel("告警设置:")
        alarm_layout.addWidget(alarm_settings_label)
        self.save_alarm_images_checkbox = QCheckBox("保存告警图片")
        alarm_layout.addWidget(self.save_alarm_images_checkbox)
        self.save_alarm_videos_checkbox = QCheckBox("保存告警视频")
        alarm_layout.addWidget(self.save_alarm_videos_checkbox)

        # 告警时长和生成间隔
        self.alarm_duration_spinbox = QSpinBox()
        self.alarm_duration_spinbox.setRange(1, 60)
        self.alarm_duration_spinbox.setValue(5)
        alarm_layout.addWidget(QLabel("告警视频时长(秒):"))
        alarm_layout.addWidget(self.alarm_duration_spinbox)

        self.alarm_interval_spinbox = QSpinBox()
        self.alarm_interval_spinbox.setRange(1, 60)
        self.alarm_interval_spinbox.setValue(10)
        alarm_layout.addWidget(QLabel("告警生成间隔(秒):"))
        alarm_layout.addWidget(self.alarm_interval_spinbox)

        # 告警记录表格
        self.alarm_table = QTableWidget()
        self.alarm_table.setColumnCount(5)
        self.alarm_table.setHorizontalHeaderLabels(["时间", "类别", "置信度", "坐标", "图片/视频"])
        alarm_layout.addWidget(self.alarm_table)

        self.alarm_tab.addTab(alarm_tab, "告警面板")

    def create_log_tab(self):
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)

        # 日志记录表格
        self.log_table = QTableWidget()
        self.log_table.setColumnCount(4)
        self.log_table.setHorizontalHeaderLabels(["时间", "类别", "置信度", "坐标"])
        log_layout.addWidget(self.log_table)

        self.log_tab.addTab(log_tab, "日志面板")

    def open_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "打开图片", "", "Images (*.png *.xpm *.jpg *.bmp *.gif)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.update_frame()

    def open_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "打开视频", "", "Videos (*.mp4 *.avi *.mkv)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.timer.start(30)

    def open_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)

    def open_rtsp(self):
        rtsp_url, ok = QInputDialog.getText(self, "打开RTSP流", "请输入RTSP地址:")
        if ok and rtsp_url:
            self.cap = cv2.VideoCapture(rtsp_url)
            self.timer.start(30)

    def start_inference(self):
        if self.cap is not None:
            self.timer.start(30)

    def stop_inference(self):
        self.timer.stop()

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            results = self.model(frame) if self.model else []
            annotated_frame = results[0].plot() if results else frame

            height, width, channel = annotated_frame.shape
            bytes_per_line = 3 * width
            q_img = QImage(annotated_frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            self.display_label.setPixmap(QPixmap.fromImage(q_img))

            # 更新告警记录和日志
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    label = result.names[int(box.cls[0])]
                    confidence = float(box.conf[0])
                    self.add_alarm_record(label, confidence, (x1, y1, x2, y2))
                    self.add_log_record(label, confidence, (x1, y1, x2, y2))

    def add_alarm_record(self, label, confidence, coords):
        row_count = self.alarm_table.rowCount()
        self.alarm_table.insertRow(row_count)
        self.alarm_table.setItem(row_count, 0, QTableWidgetItem("当前时间"))
        self.alarm_table.setItem(row_count, 1, QTableWidgetItem(label))
        self.alarm_table.setItem(row_count, 2, QTableWidgetItem(f"{confidence:.2f}"))
        self.alarm_table.setItem(row_count, 3, QTableWidgetItem(f"{coords}"))

    def add_log_record(self, label, confidence, coords):
        row_count = self.log_table.rowCount()
        self.log_table.insertRow(row_count)
        self.log_table.setItem(row_count, 0, QTableWidgetItem("当前时间"))
        self.log_table.setItem(row_count, 1, QTableWidgetItem(label))
        self.log_table.setItem(row_count, 2, QTableWidgetItem(f"{confidence:.2f}"))
        self.log_table.setItem(row_count, 3, QTableWidgetItem(f"{coords}"))

    def upload_model(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "上传模型", "", "Model Files (*.pt)")
        if file_path:
            self.model = YOLO(file_path)
            self.model_list.insertRow(0)
            self.model_list.setItem(0, 0, QTableWidgetItem(file_path))
            self.model_list.setItem(0, 1, QTableWidgetItem("YOLOv8"))

    def delete_model(self):
        selected_row = self.model_list.currentRow()
        if selected_row >= 0:
            self.model_list.removeRow(selected_row)
            self.model = None

    def filter_alarms(self):
        pass

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 4.2 `model_manager.py`

```python
from ultralytics import YOLO

class ModelManager:
    def __init__(self):
        self.models = []

    def load_model(self, model_path):
        model = YOLO(model_path)
        self.models.append(model)
        return model

    def get_models(self):
        return self.models

    def remove_model(self, model_index):
        if 0 <= model_index < len(self.models):
            del self.models[model_index]
```

### 4.3 `alarm_system.py`

```python
import datetime

class AlarmSystem:
    def __init__(self):
        self.alarms = []

    def add_alarm(self, label, confidence, coords):
        alarm = {
            'time': datetime.datetime.now(),
            'label': label,
            'confidence': confidence,
            'coords': coords
        }
        self.alarms.append(alarm)

    def get_alarms(self):
        return self.alarms

    def filter_alarms(self, labels):
        filtered_alarms = [alarm for alarm in self.alarms if alarm['label'] in labels]
        return filtered_alarms
```

### 4.4 `log_system.py`

```python
import datetime

class LogSystem:
    def __init__(self):
        self.logs = []

    def add_log(self, label, confidence, coords):
        log = {
            'time': datetime.datetime.now(),
            'label': label,
            'confidence': confidence,
            'coords': coords
        }
        self.logs.append(log)

    def get_logs(self):
        return self.logs
```

代码示例，仅供参考学习使用。
