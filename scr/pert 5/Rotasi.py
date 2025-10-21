import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('img/kimmy.jpg')

(h, w) = image.shape[:2]

center = (w // 2, h // 2)

angle = 45  

M = cv2.getRotationMatrix2D(center, angle, 1.0)  

rotated_image = cv2.warpAffine(image, M, (w, h))

plt.subplot(1, 2, 1)
plt.title('Citra Asli')
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

plt.subplot(1, 2, 2)
plt.title('Citra Setelah Rotasi')
plt.imshow(cv2.cvtColor(rotated_image, cv2.COLOR_BGR2RGB))
plt.show()
