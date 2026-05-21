import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

data_dict = pickle.load(open('data.pickle', 'rb'))

data = np.asarray([sample for sample in data_dict['data'] if len(sample) == 63])
labels = np.asarray([data_dict['labels'][i] for i, sample in enumerate(data_dict['data']) if len(sample) == 63])

print(f'Total valid samples: {len(data)} out of {len(data_dict["data"])}')
print(f'Number of classes: {len(np.unique(labels))}')

x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

y_predict = model.predict(x_test)
score = accuracy_score(y_test, y_predict)

print('{}% of samples were classified correctly'.format(score * 100))

f = open('model.p', 'wb')
pickle.dump({'model': model}, f)
f.close()