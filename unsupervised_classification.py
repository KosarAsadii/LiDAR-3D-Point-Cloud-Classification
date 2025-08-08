#%% Import library
import numpy as np
import open3d as o3d
import laspy
import os
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import MinMaxScaler

#%% Read point cloud
las = laspy.read('Data/TEST.las')

#%% Conver las to numpy array
pc = np.vstack([las.X, las.Y, las.Z]).transpose()
print(pc.shape)

#%% 3D point cloud visualization
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pc)
# o3d.visualization.draw_geometries([pcd])

#%% Get Information
list(las.point_format.dimension_names)

#%% Compute normal vectors
pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
# o3d.visualization.draw_geometries([pcd], point_show_normal=True)

# %% Feature extraction
intensity = las.intensity
print(intensity)
G = las.green; B = las.blue
Ind = (B-G)/(B+G)

ef = las.edge_of_flight_line
sl = las.scan_direction_flag

# %% Create Data(feature) frame & preprocessing
features = np.stack([las.Z, intensity]).transpose()

scaler = MinMaxScaler()
features = scaler.fit_transform(features)
# %% Clustering & visualization
clustering = KMeans(n_clusters=3, max_iter=1000, random_state=0).fit(features)
clustered = clustering.labels_
Counter(clustered)
clustered_pc = np.vstack([las.X, las.Y, clustered]).transpose()

geom = o3d.geometry.PointCloud()
geom.points=o3d.utility.Vector3dVector(clustered_pc)
o3d.visualization.draw_geometries([geom])

# %% Export results
output = laspy.create(point_format=las.header.point_format)
output.X = las.X
output.Y = las.Y
output.Z = las.Z
output.classification = clustered_pc[:, 2]

out_name = 'unsupervisedKMeans.las'
output.write(out_name)

#%% SpectralClustering
clustering = SpectralClustering(n_clusters=3, affinity='nearest_neighbors', n_neighbors=10, assign_labels='discretize', n_jobs=-1).fit(features)
clustered = clustering.labels_
Counter(clustered)
clustered_pc = np.vstack([las.X, las.Y, clustered]).transpose()

geom = o3d.geometry.PointCloud()
geom.points=o3d.utility.Vector3dVector(clustered_pc)
o3d.visualization.draw_geometries([geom])

# %%
output = laspy.create(point_format=las.header.point_format)
output.X = las.X
output.Y = las.Y
output.Z = las.Z
output.classification = clustered_pc[:, 2]

out_name = 'unsupervised_Spectral.las'
output.write(out_name)


