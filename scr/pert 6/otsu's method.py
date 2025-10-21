import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('img/sidikjari.jpg', cv2.IMREAD_GRAYSCALE)

_, otsu_thresholded_img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

plt.figure(figsize=(8, 6))
plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title('Citra Asli')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(otsu_thresholded_img, cmap='gray')
plt.title("Otsu's Thresholding")
plt.axis('off')

plt.show()