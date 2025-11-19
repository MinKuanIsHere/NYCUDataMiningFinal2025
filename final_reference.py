import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import auc, roc_auc_score
from sklearn.preprocessing import MinMaxScaler
import lightgbm as lgb
import os
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
import xgboost as xgb
from lightgbm import early_stopping, log_evaluation

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# ===============================
TRAIN_CSV = "train.csv"
TEST_CSV = "test.csv"
SAMPLE_SUB = "sample_submission.csv"
N_SPLITS = 5
SEED = 42

# ===============================
train = pd.read_csv(TRAIN_CSV)
test = pd.read_csv(TEST_CSV)

# ===============================
# Preprocessing
# train['concept_id'] = train['concept_id'].astype(str).apply(lambda x: x.split('_')[0])
# test['concept_id'] = test['concept_id'].astype(str).apply(lambda x: x.split('_')[0])
train['concept_list'] = train['concept_id'].astype(str).apply(lambda x: x.split('_'))
test['concept_list'] = test['concept_id'].astype(str).apply(lambda x: x.split('_'))

# ===============================
# KFold Target Encoding
def kfold_target_encoding(df, col_name, target_name, n_splits=5):
    df_encoded = pd.Series(index=df.index, dtype=float)
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    global_mean = df[target_name].mean()

    for train_idx, val_idx in kf.split(df, df[target_name]):
        train_fold = df.iloc[train_idx]
        val_fold = df.iloc[val_idx]
        means = train_fold.groupby(col_name)[target_name].mean()
        df_encoded.iloc[val_idx] = val_fold[col_name].map(means)

    df_encoded.fillna(global_mean, inplace=True)
    return df_encoded

# KFold TE
train['question_te'] = kfold_target_encoding(train, 'question_id', 'response', N_SPLITS)
# train['concept_te'] = kfold_target_encoding(train, 'concept_id', 'response', N_SPLITS)

qid_mean = train.groupby('question_id')['response'].mean().to_dict()
concept_mean_map = train.explode('concept_list').groupby('concept_list')['response'].mean().to_dict()
# cid_mean = train.groupby('concept_id')['response'].mean().to_dict()
global_mean = train['response'].mean()

def compute_concept_te(concept_list, concept_map, default):
    values = [concept_map.get(cid, default) for cid in concept_list]
    return np.mean(values)

train['concept_te'] = train['concept_list'].apply(lambda x: compute_concept_te(x, concept_mean_map, global_mean))
test['concept_te'] = test['concept_list'].apply(lambda x: compute_concept_te(x, concept_mean_map, global_mean))

test['question_te'] = test['question_id'].map(qid_mean).fillna(global_mean)
# test['concept_te'] = test['concept_id'].map(cid_mean).fillna(global_mean)

# User accuracy
user_acc_map = train.groupby('uid')['response'].mean().to_dict()
train['user_acc'] = train['uid'].map(user_acc_map).fillna(global_mean)
test['user_acc'] = test['uid'].map(user_acc_map).fillna(global_mean)

# Frequency features
train['user_count'] = train.groupby('uid')['response'].transform('count')
train['question_count'] = train.groupby('question_id')['response'].transform('count')

test['user_count'] = test['uid'].map(train.groupby('uid')['response'].count()).fillna(0)
test['question_count'] = test['question_id'].map(train.groupby('question_id')['response'].count()).fillna(0)

# ===============================
# Final Features
features = [
    'question_te',
    'concept_te',
    'user_acc',
    'user_count',
    'question_count'
]

X = train[features]
y = train['response']
X_test = test[features]

# Normalize
scaler = MinMaxScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=features)
X_test = pd.DataFrame(scaler.transform(X_test), columns=features)

# ===============================
oof_preds_lgb = np.zeros(len(X))
test_preds_lgb = np.zeros(len(X_test))

oof_preds_cat = np.zeros(len(X))
test_preds_cat = np.zeros(len(X_test))

oof_preds_xgb = np.zeros(len(X))
test_preds_xgb = np.zeros(len(X_test))

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    print(f"\nFold {fold + 1}")
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

    # LightGBM
    lgb_model = lgb.LGBMClassifier(
        objective='binary',
        metric='auc',
        learning_rate=0.01,
        num_leaves=256,
        max_depth=-1,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=1.0,
        reg_lambda=1.0,
        n_estimators=3000,
        random_state=SEED + fold,
        device='cpu',
        verbose=0
    )
    lgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            early_stopping(stopping_rounds=100),
            log_evaluation(100)
        ]
    )
    oof_preds_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]
    test_preds_lgb += lgb_model.predict_proba(X_test)[:, 1] / N_SPLITS
    # CatBoost
    cat_model = CatBoostClassifier(
        iterations=3000,
        learning_rate=0.03,
        depth=9,
        eval_metric='AUC',
        loss_function='Logloss',
        random_seed=SEED + fold,
        od_type='Iter',
        od_wait=100,
        task_type='CPU',  
        verbose=0
    )
    cat_model.fit(
        X_tr, y_tr,
        eval_set=(X_val, y_val),
        use_best_model=True,
        verbose=0
    )
    oof_preds_cat[val_idx] = cat_model.predict_proba(X_val)[:, 1]
    test_preds_cat += cat_model.predict_proba(X_test)[:, 1] / N_SPLITS
    # XGBoost
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='auc',
        learning_rate=0.01,
        max_depth=9,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=1.0,
        reg_lambda=1.0,
        n_estimators=3000,
        random_state=SEED + fold,
        use_label_encoder=False,
        verbosity=0,
        early_stopping_rounds=50,
        tree_method='hist'
    )
    xgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=0
    )
    oof_preds_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]
    test_preds_xgb += xgb_model.predict_proba(X_test)[:, 1] / N_SPLITS

print(f"\nLightGBM OOF AUC: {roc_auc_score(y, oof_preds_lgb):.5f}")
print(f"XGBoost OOF AUC: {roc_auc_score(y, oof_preds_xgb):.5f}")
print(f"CatBoost OOF AUC: {roc_auc_score(y, oof_preds_cat):.5f}")

# ===============================
meta_features_train = np.vstack([oof_preds_lgb, oof_preds_cat, oof_preds_xgb]).T
meta_features_test = np.vstack([test_preds_lgb, test_preds_cat, test_preds_xgb]).T

meta_model = LogisticRegression(random_state=SEED)
meta_model.fit(meta_features_train, y)

meta_pred = meta_model.predict_proba(meta_features_test)[:, 1]

meta_oof_pred = meta_model.predict_proba(meta_features_train)[:, 1]
print(f"Stacking Model OOF AUC: {roc_auc_score(y, meta_oof_pred):.5f}")

# ===============================
submission = pd.read_csv(SAMPLE_SUB)
submission['response'] = meta_pred
submission.to_csv("stacking_version.csv", index=False)
print("Submission saved as stacking_version.csv")