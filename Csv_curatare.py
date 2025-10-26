import pandas as pd


train = pd.read_csv('f1_training_dataset_2023_2024.csv')
print(train.head())

#2 Convertim coloane, date la datetime
train['date'] = pd.to_datetime(train['date'], errors = 'coerce')

#3 Cream indicator de lipsuri pentru datele despre circuit
train['missing_circuit_data'] = train['circuit_past_best'].isna().astype(int)

#4.completam valorile lipsa cu mediana globala
for col in ['circuit_past_best', 'circuit_past_avg']:
    train[col] = train[col].fillna(train[col].median())

#5.cream un indicator pentru DNF
train['dnf_flag'] = (train['status'] != 'Finished').astype(int)

train.to_csv("train_curatat.csv", index=False)
print("Am salvat train_curatat.csv")