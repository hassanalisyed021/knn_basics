import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.metrics import accuracy_score 

df = pd.read_csv("test1.csv")

x = df[["pl","pw"]]
y = df["l"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

knn_euclidean = KNeighborsClassifier(metric='euclidean')
knn_euclidean.fit(x_train,y_train)
pred_euclidean=knn_euclidean.predict(x_test)
acc_euclidean = accuracy_score(y_test,pred_euclidean)
print(acc_euclidean)

knn_manhattan = KNeighborsClassifier(metric='manhattan')
knn_manhattan.fit(x_train,y_train)
pred_manhattan = knn_manhattan.predict(x_test)
acc_manhattan = accuracy_score(y_test,pred_euclidean)

print(acc_manhattan)

if acc_manhattan==acc_euclidean:
    print(f"accuracy is equal {acc_euclidean} = {acc_manhattan}")
else:
    print("not equal")