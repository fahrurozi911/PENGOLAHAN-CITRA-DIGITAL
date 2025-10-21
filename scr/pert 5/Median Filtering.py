import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('img/kimmy.jpg', 0)

filtered_image = cv2.medianBlur(image, 5) 

plt.subplot(1, 2, 1)
plt.title('Citra Asli')
plt.imshow(image, cmap='gray')

plt.subplot(1, 2, 2)
plt.title('Citra Setelah Median Filtering')
plt.imshow(filtered_image, cmap='gray')

plt.show()