import cv2
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

image = cv2.imread('img/bunga.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

pixel_values = image.reshape((-1, 3))
pixel_values = np.float32(pixel_values)

k = 3
kmeans = KMeans(n_clusters=k, random_state=0, n_init=10)
kmeans.fit(pixel_values)

segmented_image = kmeans.cluster_centers_[kmeans.labels_]
segmented_image = segmented_image.reshape(image.shape).astype(np.uint8)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title('Citra Asli')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(segmented_image)
plt.title('Segmentasi Warna K-Means')
plt.axis('off')

plt.show()