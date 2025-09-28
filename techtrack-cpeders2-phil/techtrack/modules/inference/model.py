import cv2 as cv
import numpy as np
from typing import List, Tuple



class Detector:
    """
    A class that represents an object detection model using OpenCV's DNN module
    with a YOLO-based architecture.
    """

    def __init__(self, weights_path: str, config_path: str, class_path: str, score_threshold: float=.5) -> None:
        """
        Initializes the YOLO model by loading the pre-trained network and class labels.

        :param weights_path: Path to the pre-trained YOLO weights file.
        :param config_path: Path to the YOLO configuration file.
        :param class_path: Path to the file containing class labels.

        :ivar self.net: The neural network model loaded from weights and config files.
        :ivar self.classes: A list of class labels loaded from the class_path file.
        :ivar self.img_height: Height of the input image/frame.
        :ivar self.img_width: Width of the input image/frame.
        """
        self.net = cv.dnn.readNet(weights_path, config_path)

        # Load class labels
        with open(class_path, "r") as f:
            self.classes = [line.strip() for line in f.readlines()]
        #print(f'Classes: {self.classes}')

        self.img_height: int = 0
        self.img_width: int = 0

        self.score_threshold = score_threshold

    def predict(self, preprocessed_frame: np.ndarray) -> List[np.ndarray]:
        """
        Runs the YOLO model on a single input frame and returns raw predictions.

        :param preprocessed_frame: A single image frame that has been preprocessed 
                                   for YOLO model inference (e.g., resized and normalized).

        :return: A list of NumPy arrays containing the raw output from the YOLO model.
                 Each output consists of multiple detections with bounding boxes, 
                 confidence scores, and class probabilities.

        :ivar self.img_height: The height of the input image/frame.
        :ivar self.img_width: The width of the input image/frame.

        **YOLO Output Format:**
        Each detection in the output contains:
        - First 4 values: Bounding box center x, center y, width, height.
        - 5th value: Confidence score.
        - Remaining values: Class probabilities for each detected object.

        **Reference:**
        - OpenCV YOLO Documentation: 
          https://opencv-tutorial.readthedocs.io/en/latest/yolo/yolo.html#create-a-blob
        """
        self.img_height, self.img_width = preprocessed_frame.shape[:2]
        #print(f'Image height: {self.img_height}, Image width: {self.img_width}')

        # TASK: Use the YOLO model to return all raw outputs
        layer_names = self.net.getLayerNames()
        output_layers = [layer_names[i-1] for i in self.net.getUnconnectedOutLayers()]
        blob = cv.dnn.blobFromImage(preprocessed_frame, 1/255.0, (416, 416), mean=(0, 0, 0), swapRB=True, crop=False)
        self.net.setInput(blob)
        self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)

        # Return model outputs:
        outputs = self.net.forward(output_layers)
        #print(f'Num outputs before combined: {len(outputs)}')
        outputs = np.vstack(outputs)
        #print(f'Num total predictions in combined outputs: {len(outputs)}')
        return outputs

    def post_process(
        self, predict_output: List[np.ndarray]
    ) -> Tuple[List[List[int]], List[int], List[float], List[np.ndarray]]:
        """
        Processes the raw YOLO model predictions and filters out low-confidence detections.

        :param predict_output: A list of NumPy arrays containing raw predictions 
                               from the YOLO model.

        :return: A tuple containing:
            - **bboxes (List[List[int]])**: List of bounding boxes as `[x, y, width, height]`, 
              where (x, y) represents the top-left corner.
            - **class_ids (List[int])**: List of detected object class indices.
            - **confidence_scores (List[float])**: List of confidence scores for each detection.
            - **class_scores (List[np.ndarray])**: List of all class-specific confidence scores.

        **Post-processing steps:**
        1. Extract bounding box coordinates from YOLO output.
        2. Compute class probabilities and determine the most likely class.
        3. Filter out detections below the confidence threshold.
        4. Convert bounding box coordinates from center-based format to 
           top-left corner format.

        **Bounding Box Conversion:**
        YOLO outputs bounding box coordinates in the format:
        ```
        center_x, center_y, width, height
        ```
        This function converts them to:
        ```
        x, y, width, height
        ```
        where (x, y) is the top-left corner.

        **Reference:**
        - OpenCV YOLO Documentation: 
          https://opencv-tutorial.readthedocs.io/en/latest/yolo/yolo.html#create-a-blob
        """
        
        # TASK: Use the YOLO model to return list of NumPy arrays filtered
        #         by processing the raw YOLO model predictions and filters out 
        #         low-confidence detections (i.e., < score_threshold). Use the logic
        #         in Line 83-88.
        def bbox_conversion(box):
            centerX, centerY, width, height = box
            x = centerX - (width / 2)
            y = centerY - (height / 2)
            x = max(0, x)
            y = max(0, y)
            w = min(width, 1 - x)
            h = min(height, 1 - y)
            return [x, y, w, h]

        bboxes = []
        class_ids = []
        confidence_scores = []
        class_scores = []

        if not isinstance(predict_output, list):
            predict_output = [predict_output]

        for prediction in predict_output:
            #print(f'Prediction: {prediction}')
            #print(f'Prediction shape: {prediction.shape}')
            if prediction.ndim == 1:
                prediction = prediction[np.newaxis, :]
            #print(f'Prediction after newaxis if needed: {prediction}')
            for pred in prediction:
                scores = pred[5:]
                #print(f'Scores: {scores}')
                if len(scores) == 0:
                    continue
                class_id = np.argmax(scores)
                confidence = pred[4]
                #print(f'Confidence: {confidence}')
                if confidence > self.score_threshold:
                    box = bbox_conversion(pred[:4])
           
                    bboxes.append(box)
                    #print(f'Confidence: {confidence}')
                    #print(f'Bbox coords: {prediction[:4]}')
                    class_ids.append(class_id)
                    confidence_scores.append(confidence)
                    class_scores.append(scores)

        # Return these variables in order:
        return bboxes, class_ids, confidence_scores, class_scores
    


"""
EXAMPLE USAGE:
model = Detector()

# Perform object detection on the current frame
predictions = self.detector.predict(frame)

# Extract bounding boxes, class IDs, confidence scores, and class-specific scores
bboxes, class_ids, confidence_scores, class_scores = self.detector.post_process(
    predictions
)
"""
if __name__ == "__main__":

    model = Detector("C:/Users/cpederse/AI_Enabled_Systems/techtrack-cpeders2-phil/techtrack/storage/yolo_models/yolov4-tiny-logistics_size_416_1.weights",
                    "C:/Users/cpederse/AI_Enabled_Systems/techtrack-cpeders2-phil/techtrack/storage/yolo_models/yolov4-tiny-logistics_size_416_1.cfg", 
                    "C:/Users/cpederse/AI_Enabled_Systems/techtrack-cpeders2-phil/techtrack/storage/yolo_models/logistics.names")

    image = cv.imread("C:/Users/cpederse/AI_Enabled_Systems/techtrack-cpeders2-phil/techtrack/storage/logistics/-_10_jpg.rf.7216b8fd23d002354ad6cdd0d7691cd5.jpg")
    cv.imshow("Test frame", image)
    cv.waitKey(0)
    cv.destroyAllWindows()
    predictions = model.predict(image)
    detection1 = np.array([0.5, 0.5, 0.2, 0.2, 0.9, 0.1, 0.8, 0.05])
    bboxes, class_ids, confidence_scores, class_scores = model.post_process(detection1)
    print(f'Bbox coords: {bboxes}')
