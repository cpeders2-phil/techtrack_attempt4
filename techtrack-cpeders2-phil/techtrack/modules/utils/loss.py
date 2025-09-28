import itertools
import numpy as np

class Loss:
    """
    *Modified* YOLO Loss for Hard Negative Mining.

    Attributes:
        num_classes (int): Number of classes.
        iou_threshold (float): Intersection over Union (IoU) threshold.
        lambda_coord (float): Weighting factor for localization loss.
        lambda_noobj (float): Weighting factor for no object confidence loss.
    """

    def __init__(self, iou_threshold=0.5, lambda_coord=0.5, lambda_obj=0.5, lambda_noobj=0.5, lambda_cls=0.5, num_classes=20):
        """
        Initialize the Loss object with the given parameters.

        Internal Process:
        1. Stores the provided hyperparameters as instance attributes.
        2. Defines the column names for loss components to track them in results.

        Args:
            num_classes (int): Number of classes.
            lambda_coord (float): Weighting factor for localization loss.
            lambda_obj (float): Weighting factor for objectness loss.
            lambda_noobj (float): Weighting factor for no object confidence loss.
            lambda_cls (float): Weighting factor for classification loss.
        """
        self.num_classes = num_classes
        self.lambda_coord = lambda_coord
        self.lambda_cls = lambda_cls
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        self.columns = [
            'total_loss', 
            'loc_loss', 
            'conf_loss_obj', 
            'conf_loss_noobj', 
            'class_loss'
        ]
        self.iou_threshold = iou_threshold
    
    def get_predictions(self, predictions):
        """
        Extracts bounding box coordinates, objectness scores, and class scores from predictions.

        Internal Process:
        1. Iterates over predictions to extract bounding box coordinates.
        2. Extracts objectness scores.
        3. Extracts class scores.

        Args:
            predictions (list): List of predicted bounding boxes and associated scores.
        
        Returns:
            tuple: (bounding boxes, objectness scores, class scores)
        """
        print("predictions:", predictions)
        print("type:", type(predictions))
        print("length:", len(predictions))
        bboxes = []
        obj_scores = []
        class_scores = []
        for pred in predictions:
            bboxes.append(pred[0][:4])  
            obj_scores.append(pred[0][4])  
            class_scores.append(pred[0][5:])
        bboxes = np.array(bboxes)
        obj_scores = np.array(obj_scores)
        class_scores = np.array(class_scores)  
        return bboxes, obj_scores, class_scores 
    
    def get_annotations(self, annotations):
        """
        Extract ground truth bounding boxes and class IDs from annotations.
        
        Internal Process:
        1. Iterates over annotations to extract bounding box coordinates.
        2. Extracts the corresponding class labels.
        
        Args:
            annotations (list): List of ground truth annotations.
        
        Returns:
            tuple: (ground truth bounding boxes, class labels)
        """
        #def bbox_conversion(box):
            #centerX, centerY, width, height = box
            #x = centerX - (width / 2)
            #y = centerY - (height / 2)
            #return [x, y, width, height]
        class_labels = []
        bboxes = []
        for ann in annotations:
            class_labels.append(int(ann[0]))
            box = ann[1:]
            bboxes.append(box)
        bboxes = np.array(bboxes)
        class_labels = np.array(class_labels)
        return bboxes, class_labels
    
    
            

    def compute(self, predictions, annotations):
        """
        Compute the YOLO loss components.

        Internal Process:
        1. Extracts predictions and annotations of a single image/frame.
        2. Iterates through annotations to compute localization, confidence, and class loss.
        3. Computes total loss using predefined weighting factors.

        Args:
            predictions (list): List of predictions of a single image.
            annotations (list): List of ground truth annotations of a single image.

        Returns:
            dict: Dictionary containing the computed loss components.
        """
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
        
        def calculate_loc_loss(pred_box, true_box):
            pred_x, pred_y, pred_w, pred_h = pred_box
            true_x, true_y, true_w, true_h = true_box
            
            loss_x = (pred_x - true_x) ** 2
            loss_y = (pred_y - true_y) ** 2
            loss_w = (pred_w - true_w) ** 2
            loss_h = (pred_h - true_h) ** 2
            
            loc_loss = loss_x + loss_y + loss_w + loss_h
            return loc_loss
        
        def calculate_class_loss(pred_scores, true_class_id):
            num_classes = len(pred_scores)
            true_class_vector = np.zeros(num_classes)
            true_class_vector[true_class_id] = 1
            
            class_loss = np.sum((pred_scores - true_class_vector) ** 2)
            return class_loss
        
        def calculate_conf_loss(pred_conf, pred_scores, true_conf):
            obj_class = np.argmax(pred_scores)
            total_pred_obj_conf = pred_conf * pred_scores[obj_class]
            conf_loss = (total_pred_obj_conf - true_conf) ** 2
            return conf_loss
        

        loc_loss = 0 # localization loss
        class_loss = 0 # classification loss
        conf_loss_obj = 0 # with object (or confidence) loss
        conf_loss_noobj = 0 # no object (or confidence) loss
        total_loss = 0 # aggregate loss including loc_loss, class_loss, conf_loss_obj, etc.

        # TASK: Complete this method to compute the Loss function.
        #         This method calculates the localization, objectness 
        #         (or confidence) and classification loss.
        #         This method will be called in the HardNegativeMiner class.
        #         ----------------------------------------------------------
        #         HINT: For simplicity complete use get_predictions(), get_annotations().
        #         You may add class methods to improve the readability of this code. 
        pred_bboxes, pred_conf_scores, pred_class_scores = self.get_predictions(predictions)
        true_bboxes, true_class_ids = self.get_annotations(annotations)

        for pred_idx, pred_box in enumerate(pred_bboxes):
            best_iou = 0
            best_gt_idx = -1
            print(f'Predicted box {pred_idx}: {pred_box}')

            for gt_idx, (true_box, true_class_id) in enumerate(zip(true_bboxes, true_class_ids)):
                print(f'  Ground truth box {gt_idx}: {true_box}, class ID: {true_class_id}')
                iou_value = iou(pred_box, true_box)
                if iou_value > best_iou:
                    best_iou = iou_value
                    best_gt_idx = gt_idx
            print(f'Best IoU for predicted box {pred_idx}: {best_iou} with ground truth box {best_gt_idx}')
            # Calculate losses based on best match
            if best_iou > self.iou_threshold:
                true_box = true_bboxes[best_gt_idx]
                true_class_id = true_class_ids[best_gt_idx]
                
                loc_loss += calculate_loc_loss(pred_box, true_box)
                class_loss += calculate_class_loss(pred_class_scores[pred_idx], true_class_id)
                conf_loss_obj += calculate_conf_loss(pred_conf_scores[pred_idx], pred_class_scores[pred_idx], 1)
            else:
                conf_loss_noobj += calculate_conf_loss(pred_conf_scores[pred_idx], pred_class_scores[pred_idx], 0)

    # Combine with weights once at the end
        total_loss = (
        self.lambda_coord * loc_loss
        + self.lambda_cls * class_loss
        + self.lambda_obj * conf_loss_obj
        + self.lambda_noobj * conf_loss_noobj
        )

        return {
            "total_loss": total_loss, 
            "loc_loss": loc_loss, 
            "conf_loss_obj": conf_loss_obj, 
            "conf_loss_noobj": conf_loss_noobj, 
            "class_loss": class_loss
        }

#predictions = ([[0.5191680341959, 0.1516842395067215, 0.2445142, 0.46021745], [0.5272517800331116, 0.15257729589939117, 0.23794699, 0.48452738], [0.5320649445056915, 0.3504534363746643, 0.380704, 0.6143849], [0.559914156794548, 0.4905784875154495, 
#0.3472195, 0.48316857]], [10, 10, 8, 8], [0.75623554, 0.97599006, 0.50504947, 0.6420243], [
    #np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.75488687, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
    #np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.97143596, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
    #np.array([0, 0, 0, 0, 0, 0, 0, 0, 0.5050164, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
    #np.array([0, 0, 0, 0, 0, 0, 0, 0, 0.6420203, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
#])

#file = "C:/Users/cpederse/AI_Enabled_Systems/techtrack-cpeders2-phil/techtrack/storage/logistics/-_10_jpg.rf.7216b8fd23d002354ad6cdd0d7691cd5.txt"
#annotation_list = []
#with open(file, "r") as f:
    #for line in f:
        # Split line into values, convert to float (or int for the first one if needed)
        #values = line.strip().split()
        #values = [float(v) for v in values]  # all as floats
        #annotation_list.append(values)
#annotations = [[0, 10, 10, 20, 20]]
#predictions_A = [[[10, 10, 20, 20, 0.9, 0.8, 0.1, 0.1]]]
#predictions_B = [[[10, 10, 20, 20, 0.9, 0.3, 0.35, 0.35]]]
#loss_calculator = Loss(iou_threshold=0.5, lambda_coord=0.5, lambda_obj=0.5, lambda_noobj=0.5, lambda_cls=0.5, num_classes=20)
#print(loss_calculator.compute(predictions_A, annotations))
#print(loss_calculator.compute(predictions_B, annotations))
