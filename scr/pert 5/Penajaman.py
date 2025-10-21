import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('img/kimmy.jpg', cv2.IMREAD_GRAYSCALE)

laplacian_filter = np.array([[0, -1, 0],
                             [-1, 5, -1],
                             [0, -1, 0]])

sharpened_image = cv2.filter2D(image, -1, laplacian_filter)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title('Citra Asli')
plt.imshow(image, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title('Citra Setelah Penajaman')
plt.imshow(sharpened_image, cmap='gray')
plt.axis('off')

plt.show()
