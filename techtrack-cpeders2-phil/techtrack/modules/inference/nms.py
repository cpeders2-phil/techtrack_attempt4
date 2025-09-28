import numpy as np
from typing import List, Tuple
#from techtrack.modules.inference.model import Detector
import cv2 as cv
import copy


class NMS:
    """
    Implements Non-Maximum Suppression (NMS) to filter redundant bounding boxes 
    in object detection.

    This class takes bounding boxes, confidence scores, and class IDs and applies 
    NMS to retain only the most relevant bounding boxes based on confidence scores 
    and Intersection over Union (IoU) thresholding.
    """

    def __init__(self, score_threshold: float, nms_iou_threshold: float) -> None:
        """
        Initializes the NMS filter with confidence and IoU thresholds.

        :param score_threshold: The minimum confidence score required to retain a bounding box.
        :param nms_iou_threshold: The Intersection over Union (IoU) threshold for non-maximum suppression.

        :ivar self.score_threshold: The threshold below which detections are discarded.
        :ivar self.nms_iou_threshold: The IoU threshold that determines whether two boxes 
                                      are considered redundant.
        """
        self.score_threshold = score_threshold
        self.nms_iou_threshold = nms_iou_threshold

    def filter(
        self,
        bboxes: List[List[int]],
        class_ids: List[int],
        scores: List[float],
        class_scores: List[float],
    ) -> Tuple[List[List[int]], List[int], List[float], List[float]]:
        """
        Applies Non-Maximum Suppression (NMS) to filter overlapping bounding boxes.

        :param bboxes: A list of bounding boxes, where each box is represented as 
                       [x, y, width, height]. (x, y) is the top-left corner.
        :param class_ids: A list of class IDs corresponding to each bounding box.
        :param scores: A list of confidence scores for each bounding box.
        :param class_scores: A list of class-specific scores for each detection.

        :return: A tuple containing:
            - **filtered_bboxes (List[List[int]])**: The final bounding boxes after NMS.
            - **filtered_class_ids (List[int])**: The class IDs of retained bounding boxes.
            - **filtered_scores (List[float])**: The confidence scores of retained bounding boxes.
            - **filtered_class_scores (List[float])**: The class-specific scores of retained boxes.

        **How NMS Works:**
        - The function selects the bounding box with the highest confidence.
        - It suppresses any boxes that have a high IoU (overlapping area) with this selected box.
        - This process is repeated until all valid boxes are retained.

        **Example Usage:**
        ```python
        nms_processor = NMS(score_threshold=0.5, nms_iou_threshold=0.4)
        final_bboxes, final_class_ids, final_scores, final_class_scores = nms_processor.filter(
            bboxes, class_ids, scores, class_scores
        )
        ```
        """

        # TASK: Apply Non-Maximum Suppression (NMS) to filter overlapping bounding boxes.
        #         DO NOT USE **cv2.dnn.NMSBoxes()** for this Assignment. For Assignment 2, you will be
        #         permitted to use this function.
        def iou(box_a, box_b):
            # get coordinates of overlap rectangle
            x_1 = max(box_a[0], box_b[0])
            y_1 = max(box_a[1], box_b[1])
            x_2 = min(box_a[0] + box_a[2], box_b[0] + box_b[2])
            y_2 = min(box_a[1] + box_a[3], box_b[1] + box_b[3])
            #print(f'Overlap rectangle: ({x_1}, {y_1}), ({x_2}, {y_2})')

            # calculate area of overlap rectangle
            overlap_width = max(0, x_2 - x_1)
            overlap_height = max(0, y_2 - y_1)
            overlap_area = overlap_width * overlap_height
            #print(f'Overlap area: {overlap_area}')

            # calculate area of both bounding boxes
            box_a_area = box_a[2] * box_a[3]
            box_b_area = box_b[2] * box_b[3]
            #print(f'Box A area: {box_a_area}, Box B area: {box_b_area}')

            # calculate IoU
            union_area = box_a_area + box_b_area - overlap_area
            if union_area == 0:
                return 0.0
            else:
                iou_value = overlap_area / union_area
                #print(f'IoU: {iou_value}')
                return iou_value
        
        def suppress(boxes, scores, iou_threshold, score_threshold):
            indices_to_keep = [i for i, s in enumerate(scores) if s >= score_threshold]
            #print(f'Initial indices above score threshold: {indices_to_keep}')
            boxes = [boxes[i] for i in indices_to_keep]
            if not boxes:
                return []
            # Store indices separately, don’t modify original boxes
            indexed_boxes = [(box, idx) for idx, box in enumerate(boxes)]
            indices_to_keep = []

            while indexed_boxes:
                # Always pick the highest-score box (already sorted before calling this)
                current_box, current_idx = indexed_boxes.pop(0)
                indices_to_keep.append(current_idx)

                # Keep only boxes with IoU <= threshold
                new_boxes = []
                for box, idx in indexed_boxes:
                    iou_value = iou(current_box, box)
                    #print(f'Comparing box {current_box} with {box}, IoU: {iou_value}')
                    if iou_value <= iou_threshold:
                        new_boxes.append((box, idx))
                indexed_boxes = new_boxes
            #print(f'Indices to keep: {indices_to_keep}')
            return indices_to_keep

        

       # Get indices sorted by scores (descending)
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        # Reorder lists using sorted indices
        filtered_bboxes = [bboxes[i] for i in sorted_indices]
        filtered_class_ids = [class_ids[i] for i in sorted_indices]
        filtered_class_scores = [class_scores[i] for i in sorted_indices]
        filtered_scores = [scores[i] for i in sorted_indices]

        # Apply NMS suppression
        indices_to_keep = suppress(filtered_bboxes.copy(), filtered_scores, self.nms_iou_threshold, self.score_threshold)

        if not indices_to_keep:  # handles empty list
            return [], [], [], []

        # Keep only remaining items
        filtered_bboxes = [filtered_bboxes[i] for i in indices_to_keep]
        filtered_class_ids = [filtered_class_ids[i] for i in indices_to_keep]
        filtered_scores = [filtered_scores[i] for i in indices_to_keep]
        filtered_class_scores = [filtered_class_scores[i] for i in indices_to_keep]


        # Return these variables in order as described in Line 46-50:
        return filtered_bboxes, filtered_class_ids, filtered_scores, filtered_class_scores

#yolo_model = model.Detector("C:/Users/cpederse/AI_Enabled_Systems/techtrack-cpeders2-phil/techtrack/storage/yolo_models/yolov4-tiny-logistics_size_416_1.weights",
                #"C:/Users/cpederse/AI_Enabled_Systems/techtrack-cpeders2-phil/techtrack/storage/yolo_models/yolov4-tiny-logistics_size_416_1.cfg", 
                 #"C:/Users/cpederse/AI_Enabled_Systems/techtrack-cpeders2-phil/techtrack/storage/yolo_models/logistics.names")
#frame = cv.imread("C:/Users/cpederse/AI_Enabled_Systems/techtrack-cpeders2-phil/techtrack/storage/logistics/-_10_jpg.rf.7216b8fd23d002354ad6cdd0d7691cd5.jpg")
#cv.imshow("Test frame", frame)
#cv.waitKey(0)
#cv.destroyAllWindows

#results = yolo_model.predict(frame)
#predictions = yolo_model.post_process(results)

#print(f'Bbox coords: {predictions[0]}')
#print(f'Bbox conf scores: {predictions[2]}')
#print(f'Bbox class id: {predictions[1]}')
#print(predictions)

#frame_all_boxes = frame.copy()

#for (x, y, w, h) in predictions[0]:
    #cv.rectangle(frame_all_boxes, (x, y), (x + w, y + h), (0, 255, 0), 2) 


#cv.imshow("Image with Bounding Boxes", frame_all_boxes)
#cv.waitKey(0)
#cv.destroyAllWindows()


#cv.imwrite("C:/Users/cpederse/AI_Enabled_Systems/techtrack-cpeders2-phil/techtrack/storage/horse_image_with_bboxes.jpg", frame)

#nms_processor = NMS(score_threshold=0.5, nms_iou_threshold=0.4)
#nms_predictions = nms_processor.filter(
            #predictions[0], predictions[1], predictions[2], predictions[3]
        #)
#print(f'NMS predictions: {nms_predictions}')
#print(f'Ranked conf_scores: {final_scores}')
#print(f'Ranked class id: {final_class_ids}')
#frame_nms = frame.copy()
#for (x, y, w, h) in nms_predictions[0]:
    #cv.rectangle(frame_nms, (x, y), (x + w, y + h), (0, 255, 0), 2) 

#cv.imshow("Image with NMS", frame_nms)
#cv.waitKey(0)
#cv.destroyAllWindows()

#bboxes = [[10,10,100,100], [20,20,80,80]]
#class_ids = [0, 1]
#scores = [0.3, 0.4]
#class_scores = [0.2, 0.3]
            
#nms_processor = NMS(score_threshold=0.5, nms_iou_threshold=0.3)
#nms_predictions = nms_processor.filter(
            #bboxes, class_ids, scores, class_scores
        #)
#print(f'NMS predictions: {nms_predictions}')