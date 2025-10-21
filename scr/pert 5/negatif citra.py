import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('img/kimmy.jpg', 0)

negative_image = 255 - image

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title('Citra Asli')
plt.imshow(image, cmap='gray')
plt.axis('off')  

plt.subplot(1, 2, 2)
plt.title('Negatif Citra')
plt.imshow(negative_image, cmap='gray')
plt.axis('off') 

plt.show()