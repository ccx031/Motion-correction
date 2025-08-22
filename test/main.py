import os
import json
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from sklearn.ensemble import GradientBoostingClassifier
from imblearn.over_sampling import SMOTE
import joblib
from concurrent.futures import ThreadPoolExecutor
import tensorflow as tf

# 初始化MediaPipe
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
# try:
#     import tensorflow as tf
#     import onnx
#     from onnx_tf.backend import prepare
#     from skl2onnx import convert_sklearn
#     from skl2onnx.common.data_types import FloatTensorType
#     HAS_CONVERSION_DEPS = True
# except ImportError:
#     HAS_CONVERSION_DEPS = False

def calculate_angle(a, b, c):
    """计算三点之间的夹角（0-180度）"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180.0 else angle


class TennisActionAnalyzer:
    def __init__(self, model_path=None, annotations_dir='data/annotations'):
        # 姿势检测器
        self.pose = mp_pose.Pose(
            min_detection_confidence=0.7,   # 检测置信度阈值
            min_tracking_confidence=0.7,    # 跟踪置信度阈值（0，1）
            model_complexity=1              # 模型复杂度级别(范围012)
        )

        # 动作评估模型
        self.model = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5
        ) if model_path is None else joblib.load(model_path)

        # 反馈规则配置
        self.feedback_rules = {
            'serve': {
                'elbow_too_high': {
                    'condition': lambda x: x['forehand_elbow_angle'] > 120,
                    'suggestion': "Lower right elbow to 90-110 degree arm-torso angle"
                    # 降低右肘高度，大臂与躯干保持90-110度
                },
                'incomplete_rotation': {
                    'condition': lambda x: x['shoulder_hip_rotation'] < 30,
                    'suggestion': "Increase shoulder hip rotation angle "
                    # 增加肩髋旋转角度
                },
                'poor_balance': {
                    'condition': lambda x: x['balance_score'] < 0.7,
                    'suggestion': "Maintain balance and postural stability"
                    # 保持身体平衡，重心不要过度偏移
                },
                'insufficient_knee_bend': {
                    'condition': lambda x: x['knee_bend'] > 150,
                    'suggestion': "Increase knee curvature"  # 增加膝盖弯曲（理想值120-150度）
                }
            },
            'forehand': {
                'late_contact': {
                    'condition': lambda x: 'hand_speed' in x and x['hand_speed'] < 3.0,
                    'suggestion': "Accelerate swing and increase hand speed"  # 加速挥拍，提高手部速度
                },
                'wrist_instability': {
                    'condition': lambda x: x['forehand_wrist_angle'] < 140 or x['forehand_wrist_angle'] > 170,
                    'suggestion': "Maintain wrist stability"  # 保持手腕稳定（理想角度140-170度）Maintain wrist stability）
                },
                'low_power': {
                    'condition': lambda x: x['shoulder_hip_rotation'] < 20,
                    'suggestion': "Increase spin amplitude to enhance hitting power"  # 增加转体幅度以提升击球力量
                }
            },
            'backhand': {
                'elbow_bent': {
                    # 使用反手肘部角度（左肘）判断
                    'condition': lambda x: x['backhand_elbow_angle'] < 160,
                    'suggestion': "Keep your left arm straight"  # 保持左臂伸直
                },

                'grip_issue': {
                    'condition': lambda x: x['backhand_wrist_angle'] > 175,
                    'suggestion': "Relax your grip and slightly bend your wrist"  # 放松握拍，手腕微屈
                },
                'weight_transfer': {
                    'condition': lambda x: x['balance_score'] < 0.6,
                    'suggestion': "Insufficient center of gravity transfer"
                    # 重心转移不充分
                }
            }
        }
        # 性能优化
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.prev_landmarks = None
        self.prev_time = None

        # 加载标注数据
        self.annotations_dir = annotations_dir
        self.annotations = self._load_annotations()

    def _load_via_annotations(self, via_project_path):
        """加载VIA标注项目的JSON文件"""
        if not os.path.exists(via_project_path):
            print(f"错误: VIA标注文件 {via_project_path} 不存在")
            return None

        with open(via_project_path, 'r') as f:
            via_data = json.load(f)

        annotations = {}
        metadata = via_data.get('metadata', {})
        file_info = via_data.get('file', {})

        for fid, file_data in file_info.items():
            video_name = file_data['fname']  # 例如: "forehand_1.mp4"
            video_path = f"data/videos/{video_name}"  # 假设视频路径

            # 提取该视频的所有标注
            video_annotations = []
            for annot_id, annot_data in metadata.items():
                if annot_data['vid'] == fid:  # 匹配当前视频的标注
                    time_range = annot_data['z']  # 时间范围 [start, end] 或 [timestamp]
                    action_type = annot_data['av'].get('1', '')  # 属性值，如 "0"->"forehand"

                    if action_type and len(time_range) >= 1:
                        video_annotations.append({
                            'time_range': time_range,
                            'action_type': action_type,
                            'xy': annot_data.get('xy', [])  # 空间坐标（可选）
                        })

            if video_annotations:
                annotations[video_name] = {
                    'video_path': video_path,
                    'annotations': video_annotations
                }

        return annotations

    def _load_annotations(self):
        """加载JSON格式的标注文件（支持VIA格式和自定义格式）"""
        annotations = {}
        if not os.path.exists(self.annotations_dir):
            print(f"警告: 标注目录 {self.annotations_dir} 不存在")
            return annotations

        for filename in os.listdir(self.annotations_dir):
            filepath = os.path.join(self.annotations_dir, filename)
            if filename.endswith('.json'):
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                        # 检查是否是VIA格式
                        if 'file' in data and 'metadata' in data:
                            via_annots = self._load_via_annotations(filepath)
                            annotations.update(via_annots)
                            print(f"已加载VIA标注文件: {filename}")
                        else:
                            # 自定义格式
                            video_name = os.path.splitext(filename)[0]
                            annotations[video_name] = data
                            print(f"已加载标注文件: {filename}")
                except Exception as e:
                    print(f"加载标注文件 {filename} 出错: {str(e)}")
        return annotations

    def extract_features(self, frame):
        """从单帧提取运动特征"""
        results = self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not results.pose_landmarks:
            return None

        landmarks = results.pose_landmarks.landmark
        current_time = cv2.getTickCount() / cv2.getTickFrequency()

        # 获取关键点坐标
        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                          landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
        left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                      landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
        right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                       landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
        left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                      landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
        right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                       landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
        left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
        right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                     landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

        # 计算特征
        features = {
            'shoulder_hip_rotation': self._get_rotation_angle(landmarks),
            'balance_score': self._get_balance_score(landmarks),
            'forehand_elbow_angle': calculate_angle(left_shoulder, right_elbow, right_wrist),
            'forehand_wrist_angle': calculate_angle(right_elbow, right_wrist, [right_wrist[0] + 0.1, right_wrist[1]]),
            'backhand_elbow_angle': calculate_angle(right_shoulder, left_elbow, left_wrist),
            'backhand_wrist_angle': calculate_angle(left_elbow, left_wrist, [left_wrist[0] - 0.1, left_wrist[1]]),
            'hand_speed': self._get_hand_speed(landmarks, current_time),
            'knee_bend': self._get_knee_bend(landmarks)
        }

        self.prev_landmarks = landmarks
        self.prev_time = current_time
        return features

    def _get_rotation_angle(self, landmarks):
        """计算躯干旋转角度"""
        left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
        right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                     landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
        shoulder_center = [
            (landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x +
             landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x) / 2,
            (landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y +
             landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y) / 2
        ]
        hip_center = [(left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2]
        return calculate_angle(shoulder_center, hip_center, right_hip)

    def _get_hand_speed(self, landmarks, current_time):
        """计算手部速度"""
        if self.prev_landmarks is None or self.prev_time is None:
            return 0

        prev_left_wrist = [self.prev_landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                           self.prev_landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
        prev_right_wrist = [self.prev_landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                            self.prev_landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]

        current_left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                              landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
        current_right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]

        time_diff = current_time - self.prev_time
        if time_diff == 0:
            return 0

        left_speed = np.sqrt((current_left_wrist[0] - prev_left_wrist[0]) ** 2 +
                             (current_left_wrist[1] - prev_left_wrist[1]) ** 2) / time_diff
        right_speed = np.sqrt((current_right_wrist[0] - prev_right_wrist[0]) ** 2 +
                              (current_right_wrist[1] - prev_right_wrist[1]) ** 2) / time_diff

        return max(left_speed, right_speed)

    def _get_knee_bend(self, landmarks):
        """计算膝盖弯曲程度"""
        left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
        right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                     landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
        left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                     landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
        right_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                      landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]

        left_angle = calculate_angle(left_hip, left_knee, [left_knee[0], left_knee[1] - 0.1])
        right_angle = calculate_angle(right_hip, right_knee, [right_knee[0], right_knee[1] - 0.1])
        return min(left_angle, right_angle)

    def _get_balance_score(self, landmarks):
        """计算身体平衡分数"""
        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                          landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
        left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
        right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                     landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

        shoulder_center = [(left_shoulder[0] + right_shoulder[0]) / 2,
                           (left_shoulder[1] + right_shoulder[1]) / 2]
        hip_center = [(left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2]
        alignment = abs(shoulder_center[0] - hip_center[0])

        left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                      landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
        right_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                       landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
        stance_width = abs(left_ankle[0] - right_ankle[0])

        return 1.0 - min(alignment / stance_width if stance_width > 0 else 0, 1.0)

    def train_from_annotations(self):
        """从标注文件训练模型（支持VIA格式）"""
        if not self.annotations:
            print("错误: 没有可用的标注数据")
            return None

        features = []
        labels = []

        for video_name, data in self.annotations.items():
            video_path = data.get('video_path', f'data/videos/{video_name}.mp4')

            if not os.path.exists(video_path):
                print(f"警告: 视频文件 {video_path} 不存在")
                continue

            # 处理VIA格式的时间分段标注
            if 'annotations' in data:  # VIA格式
                for annot in data['annotations']:
                    time_range = annot['time_range']
                    action_type = annot['action_type']

                    # 分析指定时间段的视频
                    segment_features = self.analyze_video_segment(video_path, time_range)
                    for feat in segment_features:
                        feat['label'] = action_type
                        features.append(feat)
                        labels.append(action_type)
            else:  # 自定义格式
                video_features = self.analyze_video(video_path)
                action_type = data.get('action_type')

                if video_features and action_type:
                    for feat in video_features:
                        feat['label'] = action_type
                        features.append(feat)
                        labels.append(action_type)

        if not features:
            print("错误: 未能提取任何有效特征")
            return None

        feature_df = pd.DataFrame(features)
        X = feature_df.drop('label', axis=1)
        y = feature_df['label']

        # 处理数据不平衡
        smote = SMOTE(k_neighbors=3)
        X_res, y_res = smote.fit_resample(X, y)

        # 训练模型
        self.model.fit(X_res, y_res)
        print("模型训练完成!")
        return self.model

    def analyze_video_segment(self, video_path, time_range):
        """分析视频的指定时间段"""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        start_frame = int(time_range[0] * fps)
        end_frame = int(time_range[-1] * fps) if len(time_range) > 1 else start_frame + 1

        features = []
        current_frame = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or current_frame > end_frame:
                break

            if current_frame >= start_frame:
                feat = self.extract_features(frame)
                if feat:
                    features.append(feat)

            current_frame += 1

        cap.release()
        return features

    def analyze_video(self, video_path, output_csv=None):
        """处理整个视频文件"""
        cap = cv2.VideoCapture(video_path)
        features = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            feat = self.extract_features(frame)
            if feat:
                features.append(feat)

        cap.release()

        if output_csv:
            pd.DataFrame(features).to_csv(output_csv, index=False)
        return features

    def realtime_coaching(self, camera_id=0):
        """启动实时矫正系统"""
        cap = cv2.VideoCapture(camera_id)
        cv2.namedWindow('Tennis posture correction', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Tennis posture correction', 1200, 800)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            future = self.executor.submit(self._process_frame, frame.copy())
            processed_frame = future.result()

            cv2.imshow('Tennis posture correction', processed_frame)
            if cv2.waitKey(300) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        cap = cv2.VideoCapture(camera_id)
        print(f"摄像头是否打开: {cap.isOpened()}")  # 添加检查
    def _process_frame(self, frame):
        """处理单帧并添加反馈"""
        features = self.extract_features(frame)
        if features is None:
            return frame

        results = self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
        )

        evaluation = self._evaluate_swing(features)
        if evaluation['decision'] == 'incorrect':
            self._display_feedback(frame, evaluation)

        return frame

    def _evaluate_swing(self, features):
        """评估动作并生成反馈"""
        if not hasattr(self.model, 'predict_proba'):
            return {"decision": "uncertain", "suggestions": ["模型未训练"]}

        proba = self.model.predict_proba([list(features.values())])[0]
        if np.max(proba) < 0.7:
            return {"decision": "uncertain", "suggestions": ["请重复动作"]}

        pred_class = self.model.predict([list(features.values())])[0]
        suggestions = []

        for rule in self.feedback_rules.get(pred_class, {}).values():
            if rule['condition'](features):
                suggestions.append(rule['suggestion'])

        return {
            "decision": "incorrect" if suggestions else "correct",
            "confidence": np.max(proba),
            "suggestions": suggestions
        }

    def _display_feedback(self, frame, evaluation):
        """在画面上显示矫正建议"""
        cv2.putText(frame, "Suggestions:",
                    (50, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 255), 1)

        for i, suggestion in enumerate(evaluation['suggestions'][:3]):
            cv2.putText(frame, f"{i + 1}. {suggestion}",
                        (50, 60 + i * 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 255), 1)

    def save_model(self, path):
        """保存训练好的模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        print(f"模型已保存到 {path}")

    def convert_to_tflite(self, output_path):
        """将训练好的scikit-learn模型转换为TFLite格式（通过ONNX中间转换）

        参数:
            output_path: 输出的.tflite文件路径（例如: 'model.tflite'）

        返回:
            bool: 转换是否成功
        """
        try:
            # 检查模型是否已训练
            if not hasattr(self.model, 'n_features_in_'):
                print("错误: 请先训练模型")
                return False

            # 确保输出目录存在
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

            # 临时ONNX文件路径
            onnx_path = os.path.splitext(output_path)[0] + '.onnx'

            # 1. 转换为ONNX格式
            try:
                from skl2onnx import convert_sklearn
                from skl2onnx.common.data_types import FloatTensorType

                # 准备输入类型 (批处理, 特征数)
                initial_type = [('input', FloatTensorType([None, self.model.n_features_in_]))]

                # 执行转换
                onnx_model = convert_sklearn(
                    self.model,
                    initial_types=initial_type,
                    target_opset=12  # 兼容性设置
                )

                # 保存ONNX模型
                with open(onnx_path, 'wb') as f:
                    f.write(onnx_model.SerializeToString())
                print(f"临时ONNX模型已保存到 {onnx_path}")
            except ImportError:
                print("错误: 需要安装skl2onnx包，请执行: pip install skl2onnx")
                return False
            except Exception as e:
                print(f"转换为ONNX失败: {str(e)}")
                return False

            # 2. 从ONNX转换为TFLite
            try:
                import onnx
                from onnx_tf.backend import prepare
                import tensorflow as tf

                # 加载ONNX模型
                onnx_model = onnx.load(onnx_path)

                # 使用ONNX-TensorFlow转换器
                tf_rep = prepare(onnx_model)

                # 转换为TFLite
                converter = tf.lite.TFLiteConverter.from_concrete_functions(
                    [tf_rep.signatures[tf_rep.DEFAULT_SIGNATURE]])
                tflite_model = converter.convert()

                # 保存TFLite模型
                with open(output_path, 'wb') as f:
                    f.write(tflite_model)
                print(f"TFLite模型已保存到 {output_path}")

                # 清理临时文件
                try:
                    os.remove(onnx_path)
                except:
                    pass

                return True
            except ImportError:
                print("错误: 需要安装onnx和onnx-tf包，请执行: pip install onnx onnx-tf")
                return False
            except Exception as e:
                print(f"转换为TFLite失败: {str(e)}")
                return False

        except Exception as e:
            print(f"转换过程中出现意外错误: {str(e)}")
            return False


def main():
    print("网球动作矫正系统")
    print("1. 训练模型")
    print("2. 实时分析")
    print("3. 分析视频文件")
    choice = input("请选择模式 (1/2/3): ")

    analyzer = TennisActionAnalyzer()

    if choice == '1':
        print("\n开始训练模型...")
        analyzer.train_from_annotations()
        analyzer.save_model('models/tennis_coach_model.pkl')

        if HAS_CONVERSION_DEPS:
            if input("转换为TFLite格式? (y/n): ").lower() == 'y':
                success = analyzer.convert_to_tflite('models/tennis_coach_model.tflite')
                if not success:
                    print("注意: 模型转换失败，但仍可使用原始模型")
        else:
            print("注意: 缺少转换依赖，无法转换为TFLite格式")
            print("请安装所需依赖: pip install onnx onnx-tf skl2onnx")

    elif choice == '2':
        print("\n启动实时分析... (按Q键退出)")
        analyzer = TennisActionAnalyzer(model_path='models/tennis_coach_model.pkl')
        analyzer.realtime_coaching()

    elif choice == '3':
        video_path = input("请输入视频文件路径: ")
        if not os.path.exists(video_path):
            print("错误: 文件不存在")
            return

        output_csv = input("请输入特征保存路径(可选，直接回车跳过): ")
        features = analyzer.analyze_video(video_path, output_csv if output_csv else None)
        print(f"分析完成，提取到 {len(features)} 帧特征")

    else:
        print("无效选择")


if __name__ == "__main__":
    # 初始化必要目录
    os.makedirs('data/annotations', exist_ok=True)
    os.makedirs('data/videos', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    # 检查转换依赖
    try:
        import onnx
        from onnx_tf.backend import prepare
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        HAS_CONVERSION_DEPS = True
    except ImportError:
        HAS_CONVERSION_DEPS = False

    main()
