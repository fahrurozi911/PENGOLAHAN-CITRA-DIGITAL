import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('img/kimmy.jpg')

scale_factor = 0.5  

scaled_image = cv2.resize(image, None, fx=scale_factor, fy=scale_factor)

plt.subplot(1, 2, 1)
plt.title('Citra Asli')
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

plt.subplot(1, 2, 2)
plt.title('Citra Setelah Skala')
plt.imshow(cv2.cvtColor(scaled_image, cv2.COLOR_BGR2RGB))
plt.show()