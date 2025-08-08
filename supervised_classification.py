#%% Import library
import os 
import numpy as np
import open3d as o3d
import laspy
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.metrics import classification_report

# %% Read point cloud 
las = laspy.read("Data/NewArea.las")
las_class1 = laspy.read("Data/class1.las")    
las_class2 = laspy.read("Data/class2.las")    
las_class3 = laspy.read("Data/class3.las")    
las_class4 = laspy.read("Data/class4.las")    
             
#%% convert las to numpy array
pc = np.vstack([las.X, las.Y, las.Z]).transpose()                 
pc_class1 = np.vstack([las_class1.X, las_class1.Y, las_class1.Z]).transpose()
pc_class2 = np.vstack([las_class2.X, las_class2.Y, las_class2.Z]).transpose()
pc_class3 = np.vstack([las_class3.X, las_class3.Y, las_class3.Z]).transpose()
pc_class4 = np.vstack([las_class4.X, las_class4.Y, las_class4.Z]).transpose()

print(pc.shape, pc_class1.shape, pc_class2.shape, pc_class3.shape, pc_class4.shape)

#%% 3D point cloud visualization
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pc)
o3d.visualization.draw_geometries([pcd])

pcd_class1 = o3d.geometry.PointCloud()
pcd_class1.points = o3d.utility.Vector3dVector(pc_class1)
o3d.visualization.draw_geometries([pcd_class1])

pcd_class2 = o3d.geometry.PointCloud()
pcd_class2.points = o3d.utility.Vector3dVector(pc_class2)
o3d.visualization.draw_geometries([pcd_class2])

pcd_class3 = o3d.geometry.PointCloud()
pcd_class3.points = o3d.utility.Vector3dVector(pc_class3)
o3d.visualization.draw_geometries([pcd_class3])

pcd_class4 = o3d.geometry.PointCloud()
pcd_class4.points = o3d.utility.Vector3dVector(pc_class4)
o3d.visualization.draw_geometries([pcd_class4])

# %% Set labels for sample point
# Class1 sloping roof
set_class1 = set(map(tuple, pc_class1))
idx_class1 = [tuple(point) in set_class1 for point in pc]
print(pc_class1.shape, pc[idx_class1].shape)

# Class2 flat roof
set_class2 = set(map(tuple, pc_class2))
idx_class2 = [tuple(point) in set_class2 for point in pc]
print(pc_class2.shape, pc[idx_class2].shape)

# Class3 tree
set_class3 = set(map(tuple, pc_class3))
idx_class3 = [tuple(point) in set_class3 for point in pc]
print(pc_class3.shape, pc[idx_class3].shape)

# Class4 ground
set_class4 = set(map(tuple, pc_class4))
idx_class4 = [tuple(point) in set_class4 for point in pc]
print(pc_class4.shape, pc[idx_class4].shape)

#%% Define label column
labels = np.zeros((len(pc), 1))
pc_new = np.hstack([pc, labels])
print(pc_new.shape)

# set labels
pc_new[idx_class1, 3] = 1
pc_new[idx_class2, 3] = 2
pc_new[idx_class3, 3] = 3
pc_new[idx_class4, 3] = 4

Counter(pc_new[:, 3])

# %% Feature extractions
intensity = las.intensity

#%% Creating data frame & preprocessing
features = np.stack([las.Z, intensity]).transpose()
scaler = MinMaxScaler()
features = scaler.fit_transform(features)

sample_pc = pc_new[pc_new[:, 3]!=0]
sample_features = features[pc_new[:, 3]!=0]
print(sample_features.shape, sample_pc.shape)

#%% Train_test split
x = sample_features
y = sample_pc[:, 3]
print(x.shape, y.shape)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3)
print('--------Train size--------')
print(x_train.shape, y_train.shape)
print('--------Trest size--------')
print(x_test.shape, y_test.shape)

#%% Classification & visualization
clf1 = RandomForestClassifier(n_estimators=800, max_depth=3, random_state=0)
clf1.fit(x_train, y_train)
pred_test = clf1.predict(x_test)
pred_total = clf1.predict(features)

Counter(pred_test)
Counter(pred_total)
print(pred_test.shape, pred_total.shape)
classified_pc = np.stack([las.X, las.Y, las.Z, pred_total]).transpose()
print(classified_pc.shape)
#%%
geom = o3d.geometry.PointCloud()
geom.points = o3d.utility.Vector3dVector(classified_pc[:, 0:3])
o3d.visualization.draw_geometries([geom])

#%% Validation
# confusion_matrix
actual = y_test
predicted = pred_test

confusion_matrix = metrics.confusion_matrix(actual, predicted)

cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix= confusion_matrix,
                                            display_labels= ['sloping roof', 'flat roof', 'tree', 'ground'])
cm_display.plot()
plt.show()

#%% Metric
print(classification_report(actual, predicted, target_names= ['sloping roof', 'flat roof', 'tree', 'ground']))

#%% Export results
output = laspy.create(point_format=las.header.point_format)
output.X = las.X
output.Y = las.Y
output.Z = las.Z
output.classification = classified_pc[:, 3]

out_name = 'supervised_RF.las'
output.write(out_name)


#%% Classification & visualization
clf2 = KNeighborsClassifier(n_neighbors=3)
clf2.fit(x_train, y_train)
pred_test2 = clf2.predict(x_test)
pred_total2 = clf2.predict(features)

Counter(pred_test2)
Counter(pred_total2)
classified_pc2 = np.stack([las.X, las.Y, las.Z, pred_total2]).transpose()
#%%
geom2 = o3d.geometry.PointCloud()
geom2.points = o3d.utility.Vector3dVector(classified_pc2[:, 0:3])
o3d.visualization.draw_geometries([geom2])

#%% Validation
# confusion_matrix
actual2 = y_test
predicted2 = pred_test2

confusion_matrix2 = metrics.confusion_matrix(actual2, predicted2)

cm_display2 = metrics.ConfusionMatrixDisplay(confusion_matrix= confusion_matrix2,
                                            display_labels= ['sloping roof', 'flat roof', 'tree', 'ground'])
cm_display2.plot()
plt.show()

#%% Metric
print(classification_report(actual2, predicted2, target_names= ['sloping roof', 'flat roof', 'tree', 'ground']))

#%% Export results
output = laspy.create(point_format=las.header.point_format)
output.X = las.X
output.Y = las.Y
output.Z = las.Z
output.classification = classified_pc2[:, 3]

out_name = 'supervised_KNN.las'
output.write(out_name)


#%% Classification & visualization
clf3 = DecisionTreeClassifier(max_depth=3, random_state=0)
clf3.fit(x_train, y_train)
pred_test3 = clf3.predict(x_test)
pred_total3 = clf3.predict(features)

Counter(pred_test3)
Counter(pred_total3)
classified_pc3 = np.stack([las.X, las.Y, las.Z, pred_total3]).transpose()
#%%
geom3 = o3d.geometry.PointCloud()
geom3.points = o3d.utility.Vector3dVector(classified_pc3[:, 0:3])
o3d.visualization.draw_geometries([geom3])

#%% Validation
# confusion_matrix
actual3 = y_test
predicted3 = pred_test3

confusion_matrix3 = metrics.confusion_matrix(actual3, predicted3)

cm_display3 = metrics.ConfusionMatrixDisplay(confusion_matrix= confusion_matrix3,
                                            display_labels= ['sloping roof', 'flat roof', 'tree', 'ground'])
cm_display3.plot()
plt.show()

#%% Metric
print(classification_report(actual3, predicted3, target_names= ['sloping roof', 'flat roof', 'tree', 'ground']))

#%% Export results
output = laspy.create(point_format=las.header.point_format)
output.X = las.X
output.Y = las.Y
output.Z = las.Z
output.classification = classified_pc3[:, 3]

out_name = 'supervised_DT.las'
output.write(out_name)