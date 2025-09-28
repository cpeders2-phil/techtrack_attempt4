import cv2
import numpy as np
import random


class Augmenter:
    """
    A collection of dataset augmentation methods including transformations, 
    blurring, resizing, and brightness adjustments. 

    NOTE: This class is used to transform data necessary for training TechTrack's models.
          Imagine that the output of `self.transform()` is fed directly to train the model.
    
    The following transformations are included:
    - Horizontal flipping: i.e., def horizontal_flip(**kwargs)
    - Gaussian blurring: i.e., def gaussian_blur_image(**kwargs)
    - Resizing: i.e., def resize(**kwargs)
    - Brightness and contrast adjustments: i.e., def change_brightness(**kwargs)
        - HINT: you may use cv2.addWeighted()

    NOTE: These methods uses **kwargs to accept arbitrary keyword arguments,
    but explicit parameter definitions improve clarity and usability.
    - "**kwargs" reference: https://www.geeksforgeeks.org/args-kwargs-python/

    Finally, Provide a demonstration and visualizations of these methods in `notebooks/augmentation.ipynb`.
    You will define your own keywords for "**kwargs".
    """

    
    @staticmethod
    def horizontal_flip(image, **kwargs):
        """
        Horizontally flip the image.
        
        """
        flipped_image = cv2.flip(image, 1)
        return flipped_image

    @staticmethod
    def gaussian_blur(image, **kwargs):
        """
        Apply Gaussian blur to the image.
        
        """
        kernel_size = kwargs.get("kernel_size", (5, 5))
        std_dev = kwargs.get("std_dev", 0)
        blurred_image = cv2.GaussianBlur(image, kernel_size, std_dev)
        return blurred_image


    @staticmethod
    def resize(image, **kwargs):
        """
        Resize the image.
        
        """
        width = kwargs.get("width")
        height = kwargs.get("height")
        scale = kwargs.get("scale")

        if height is not None and width is not None:
            new_size = (width, height)
        elif scale is not None:
            new_size = (int(image.shape[1] * scale), int(image.shape[0] * scale))
        
        resized_image = cv2.resize(image, new_size)
        
        return resized_image

    @staticmethod
    def change_brightness(image, **kwargs):
        """
        Adjust brightness and contrast of the image.
        
        """
        value = kwargs.get("value", 0) 
        bright_adj_image = cv2.addWeighted(image, 1, image, 0, value)

        return bright_adj_image

    @staticmethod
    def transform(image, **kwargs):
        """
        Apply random augmentations from the available methods.
        
        Internal Process:
        1. A list of available augmentation functions is created.
        2. The list is shuffled to introduce randomness.
        3. A random number of augmentations is selected.
        4. The selected augmentations are applied sequentially to the image.
        
        :param image: Input image (numpy array)
        :param kwargs: Additional parameters for transformations (if any)
        :return: Augmented image
        """
        print("Transform is running!")
        methods = [
            Augmenter.horizontal_flip,
            Augmenter.gaussian_blur,
            Augmenter.resize,
            Augmenter.change_brightness
        ]
        random.shuffle(methods)
        num_transforms = random.randint(1, len(methods))
        for i in range(num_transforms):
            chosen_method = methods[i]
            print(f'Applying: {chosen_method.__name__}')
            image = chosen_method(image, **kwargs)
           
        return image
        

"""
EXAMPLE RUNNER:

# Create an instance of Augmenter
augmenter = Augmenter()

kwargs = {"image": your_image, # Numpy type
            ... # Add more...
        }

# Apply random transformations
augmented_image = augmenter.transform(**kwargs)

# Display the original and transformed images
cv2.imshow("Original Image", image)
cv2.imshow("Augmented Image", augmented_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
"""
#augmenter = Augmenter()
#image = cv2.imread("C:/Users/cpederse/AI_Enabled_Systems/techtrack-cpeders2-phil/techtrack/storage/logistics/-_10_jpg.rf.7216b8fd23d002354ad6cdd0d7691cd5.jpg")
#kwargs = {"kernel_size": (5, 5), "std_dev": 0, "width": 300, "height": 300, "scale": 0.5, "value": 50}
#augmented_image = augmenter.transform(image, **kwargs)

#cv2.imshow("Original Image", image)
#cv2.imshow("Augmented Image", augmented_image)
#cv2.waitKey(0)
#cv2.destroyAllWindows()

