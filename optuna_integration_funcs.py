"""مولّد تلقائياً — مكتبة optuna_integration لـ APL.

مكتبة optuna_integration للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية optuna_integration، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

OPTUNA_INTEGRATION_FUNCS = {
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_بو_تورتش_سامبلير": "optuna_integration.botorch.botorch.BoTorchSampler",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_بو_تورتش_سامبلير_بعد_تريال": "optuna_integration.botorch.botorch.BoTorchSampler.after_trial",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_بو_تورتش_سامبلير_ريسيد_رنج": "optuna_integration.botorch.botorch.BoTorchSampler.reseed_rng",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_بو_تورتش_سامبلير_عينة_ريلاتيف": "optuna_integration.botorch.botorch.BoTorchSampler.sample_relative",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_بو_تورتش_سامبلير_عينة_ينديبيندينت": "optuna_integration.botorch.botorch.BoTorchSampler.sample_independent",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_بو_تورتش_سامبلير_قبل_تريال": "optuna_integration.botorch.botorch.BoTorchSampler.before_trial",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_بو_تورتش_سامبلير_ينفير_ريلاتيف_سيرتش_سباك": "optuna_integration.botorch.botorch.BoTorchSampler.infer_relative_search_space",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_قباريجو_كانديداتيس_فونك": "optuna_integration.botorch.botorch.qparego_candidates_func",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_قكج_كانديداتيس_فونك": "optuna_integration.botorch.botorch.qkg_candidates_func",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_قلوجي_باريجو_كانديداتيس_فونك": "optuna_integration.botorch.botorch.qlogei_parego_candidates_func",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_قلوجي_كانديداتيس_فونك": "optuna_integration.botorch.botorch.qlogei_candidates_func",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_قني_كانديداتيس_فونك": "optuna_integration.botorch.botorch.qnei_candidates_func",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_قنيهفي_كانديداتيس_فونك": "optuna_integration.botorch.botorch.qnehvi_candidates_func",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_قهفكج_كانديداتيس_فونك": "optuna_integration.botorch.botorch.qhvkg_candidates_func",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_قي_كانديداتيس_فونك": "optuna_integration.botorch.botorch.qei_candidates_func",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_قيهفي_كانديداتيس_فونك": "optuna_integration.botorch.botorch.qehvi_candidates_func",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_لوجي_كانديداتيس_فونك": "optuna_integration.botorch.botorch.logei_candidates_func",
    "وبتونا_ينتيجراتيون_بوتورتش_بوتورتش_يهفي_كانديداتيس_فونك": "optuna_integration.botorch.botorch.ehvi_candidates_func",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_برودكاست_بروبيرتيس": "optuna_integration.pytorch_distributed.pytorch_distributed.broadcast_properties",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_تورتش_ديستريبوتيد_تريال": "optuna_integration.pytorch_distributed.pytorch_distributed.TorchDistributedTrial",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_تورتش_ديستريبوتيد_تريال_ريبورت": "optuna_integration.pytorch_distributed.pytorch_distributed.TorchDistributedTrial.report",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_تورتش_ديستريبوتيد_تريال_سوجيست_ديسكريت_ونيفورم": "optuna_integration.pytorch_distributed.pytorch_distributed.TorchDistributedTrial.suggest_discrete_uniform",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_تورتش_ديستريبوتيد_تريال_سوجيست_صحيح": "optuna_integration.pytorch_distributed.pytorch_distributed.TorchDistributedTrial.suggest_int",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_تورتش_ديستريبوتيد_تريال_سوجيست_عشري": "optuna_integration.pytorch_distributed.pytorch_distributed.TorchDistributedTrial.suggest_float",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_تورتش_ديستريبوتيد_تريال_سوجيست_كاتيجوريكال": "optuna_integration.pytorch_distributed.pytorch_distributed.TorchDistributedTrial.suggest_categorical",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_تورتش_ديستريبوتيد_تريال_سوجيست_لوجونيفورم": "optuna_integration.pytorch_distributed.pytorch_distributed.TorchDistributedTrial.suggest_loguniform",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_تورتش_ديستريبوتيد_تريال_سوجيست_ونيفورم": "optuna_integration.pytorch_distributed.pytorch_distributed.TorchDistributedTrial.suggest_uniform",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_تورتش_ديستريبوتيد_تريال_شاولد_برون": "optuna_integration.pytorch_distributed.pytorch_distributed.TorchDistributedTrial.should_prune",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_تورتش_ديستريبوتيد_تريال_ضبط_كونسترينت": "optuna_integration.pytorch_distributed.pytorch_distributed.TorchDistributedTrial.set_constraint",
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_تورتش_ديستريبوتيد_تريال_ضبط_وسير_اتر": "optuna_integration.pytorch_distributed.pytorch_distributed.TorchDistributedTrial.set_user_attr",
    "وبتونا_ينتيجراتيون_بيتورتش_ليغتنينج_بيتورتش_ليغتنينج_بي_تورتش_ليغتنينج_برونينج_رد_نداء": "optuna_integration.pytorch_lightning.pytorch_lightning.PyTorchLightningPruningCallback",
    "وبتونا_ينتيجراتيون_بيتورتش_ليغتنينج_بيتورتش_ليغتنينج_بي_تورتش_ليغتنينج_برونينج_رد_نداء_تشيك_برونيد": "optuna_integration.pytorch_lightning.pytorch_lightning.PyTorchLightningPruningCallback.check_pruned",
    "وبتونا_ينتيجراتيون_بيتورتش_ليغتنينج_بيتورتش_ليغتنينج_بي_تورتش_ليغتنينج_برونينج_رد_نداء_عند_فاليداتيون_نهاية": "optuna_integration.pytorch_lightning.pytorch_lightning.PyTorchLightningPruningCallback.on_validation_end",
    "وبتونا_ينتيجراتيون_بيتورتش_ليغتنينج_بيتورتش_ليغتنينج_بي_تورتش_ليغتنينج_برونينج_رد_نداء_عند_فيت_بدء": "optuna_integration.pytorch_lightning.pytorch_lightning.PyTorchLightningPruningCallback.on_fit_start",
    "وبتونا_ينتيجراتيون_بيتورتش_يجنيت_بيتورتش_يجنيت_بي_تورتش_يجنيت_برونينج_هاندلير": "optuna_integration.pytorch_ignite.pytorch_ignite.PyTorchIgnitePruningHandler",
    "وبتونا_ينتيجراتيون_تراكيو_تراكيو_تراكيو_رد_نداء": "optuna_integration.trackio.trackio.TrackioCallback",
    "وبتونا_ينتيجراتيون_تراكيو_تراكيو_تراكيو_رد_نداء_تراك_ين_تراكيو": "optuna_integration.trackio.trackio.TrackioCallback.track_in_trackio",
    "وبتونا_ينتيجراتيون_تفكيراس_تفكيراس_TF_كيراس_برونينج_رد_نداء": "optuna_integration.tfkeras.tfkeras.TFKerasPruningCallback",
    "وبتونا_ينتيجراتيون_تفكيراس_تفكيراس_TF_كيراس_برونينج_رد_نداء_عند_يبوتش_نهاية": "optuna_integration.tfkeras.tfkeras.TFKerasPruningCallback.on_epoch_end",
    "وبتونا_ينتيجراتيون_تينسوربورد_تينسوربورد_تينسور_بورد_رد_نداء": "optuna_integration.tensorboard.tensorboard.TensorBoardCallback",
    "وبتونا_ينتيجراتيون_تينسورفلو_تينسورفلو_تينسور_فلو_برونينج_هوك": "optuna_integration.tensorflow.tensorflow.TensorFlowPruningHook",
    "وبتونا_ينتيجراتيون_تينسورفلو_تينسورفلو_تينسور_فلو_برونينج_هوك_بداية": "optuna_integration.tensorflow.tensorflow.TensorFlowPruningHook.begin",
    "وبتونا_ينتيجراتيون_تينسورفلو_تينسورفلو_تينسور_فلو_برونينج_هوك_بعد_شغّل": "optuna_integration.tensorflow.tensorflow.TensorFlowPruningHook.after_run",
    "وبتونا_ينتيجراتيون_تينسورفلو_تينسورفلو_تينسور_فلو_برونينج_هوك_قبل_شغّل": "optuna_integration.tensorflow.tensorflow.TensorFlowPruningHook.before_run",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج": "optuna_integration.dask.dask.DaskStorage",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_إنشاء_جديد_تريال": "optuna_integration.dask.dask.DaskStorage.create_new_trial",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_إنشاء_جديد_ستودي": "optuna_integration.dask.dask.DaskStorage.create_new_study",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_احذف_ستودي": "optuna_integration.dask.dask.DaskStorage.delete_study",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_أساس_ستوراج": "optuna_integration.dask.dask.DaskStorage.get_base_storage",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_تريال": "optuna_integration.dask.dask.DaskStorage.get_trial",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_تريال_بارام": "optuna_integration.dask.dask.DaskStorage.get_trial_param",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_تريال_رقم_فروم_يد": "optuna_integration.dask.dask.DaskStorage.get_trial_number_from_id",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_تريال_يد_فروم_ستودي_يد_تريال_رقم": "optuna_integration.dask.dask.DaskStorage.get_trial_id_from_study_id_trial_number",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_ستودي_اسم_فروم_يد": "optuna_integration.dask.dask.DaskStorage.get_study_name_from_id",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_ستودي_ديريكتيونس": "optuna_integration.dask.dask.DaskStorage.get_study_directions",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_ستودي_سيستيم_اترس": "optuna_integration.dask.dask.DaskStorage.get_study_system_attrs",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_ستودي_وسير_اترس": "optuna_integration.dask.dask.DaskStorage.get_study_user_attrs",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_ستودي_يد_فروم_اسم": "optuna_integration.dask.dask.DaskStorage.get_study_id_from_name",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_كل_تريالس": "optuna_integration.dask.dask.DaskStorage.get_all_trials",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_كل_ستوديس": "optuna_integration.dask.dask.DaskStorage.get_all_studies",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_جلب_ن_تريالس": "optuna_integration.dask.dask.DaskStorage.get_n_trials",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_ضبط_تريال_بارام": "optuna_integration.dask.dask.DaskStorage.set_trial_param",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_ضبط_تريال_حالة_قيم": "optuna_integration.dask.dask.DaskStorage.set_trial_state_values",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_ضبط_تريال_سيستيم_اتر": "optuna_integration.dask.dask.DaskStorage.set_trial_system_attr",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_ضبط_تريال_وسير_اتر": "optuna_integration.dask.dask.DaskStorage.set_trial_user_attr",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_ضبط_تريال_ينتيرميديات_قيمة": "optuna_integration.dask.dask.DaskStorage.set_trial_intermediate_value",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_ضبط_ستودي_سيستيم_اتر": "optuna_integration.dask.dask.DaskStorage.set_study_system_attr",
    "وبتونا_ينتيجراتيون_داسك_داسك_داسك_ستوراج_ضبط_ستودي_وسير_اتر": "optuna_integration.dask.dask.DaskStorage.set_study_user_attr",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_وبتونا_سيرتش_CV": "optuna_integration.sklearn.sklearn.OptunaSearchCV",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_وبتونا_سيرتش_CV_بريديكت": "optuna_integration.sklearn.sklearn.OptunaSearchCV.predict",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_وبتونا_سيرتش_CV_بريديكت_بروبا": "optuna_integration.sklearn.sklearn.OptunaSearchCV.predict_proba",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_وبتونا_سيرتش_CV_بريديكت_سجل_بروبا": "optuna_integration.sklearn.sklearn.OptunaSearchCV.predict_log_proba",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_وبتونا_سيرتش_CV_ترانسفورم": "optuna_integration.sklearn.sklearn.OptunaSearchCV.transform",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_وبتونا_سيرتش_CV_ديسيسيون_فونكتيون": "optuna_integration.sklearn.sklearn.OptunaSearchCV.decision_function",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_وبتونا_سيرتش_CV_سكور": "optuna_integration.sklearn.sklearn.OptunaSearchCV.score",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_وبتونا_سيرتش_CV_ضبط_فيت_ريكويست": "optuna_integration.sklearn.sklearn.OptunaSearchCV.set_fit_request",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_وبتونا_سيرتش_CV_فيت": "optuna_integration.sklearn.sklearn.OptunaSearchCV.fit",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_وبتونا_سيرتش_CV_ينفيرس_ترانسفورم": "optuna_integration.sklearn.sklearn.OptunaSearchCV.inverse_transform",
    "وبتونا_ينتيجراتيون_سكورتش_سكورتش_سكورتش_برونينج_رد_نداء": "optuna_integration.skorch.skorch.SkorchPruningCallback",
    "وبتونا_ينتيجراتيون_سكورتش_سكورتش_سكورتش_برونينج_رد_نداء_عند_يبوتش_نهاية": "optuna_integration.skorch.skorch.SkorchPruningCallback.on_epoch_end",
    "وبتونا_ينتيجراتيون_شاب_شاب_شابلي_يمبورتانك_يفالواتور": "optuna_integration.shap.shap.ShapleyImportanceEvaluator",
    "وبتونا_ينتيجراتيون_شاب_شاب_شابلي_يمبورتانك_يفالواتور_يفالوات": "optuna_integration.shap.shap.ShapleyImportanceEvaluator.evaluate",
    "وبتونا_ينتيجراتيون_فاستيف_2_فاستيف_2_فاست_AIV_2_برونينج_رد_نداء": "optuna_integration.fastaiv2.fastaiv2.FastAIV2PruningCallback",
    "وبتونا_ينتيجراتيون_فاستيف_2_فاستيف_2_فاست_AIV_2_برونينج_رد_نداء_بعد_فيت": "optuna_integration.fastaiv2.fastaiv2.FastAIV2PruningCallback.after_fit",
    "وبتونا_ينتيجراتيون_فاستيف_2_فاستيف_2_فاست_AIV_2_برونينج_رد_نداء_بعد_يبوتش": "optuna_integration.fastaiv2.fastaiv2.FastAIV2PruningCallback.after_epoch",
    "وبتونا_ينتيجراتيون_كاتبوست_كاتبوست_كات_بوست_برونينج_رد_نداء": "optuna_integration.catboost.catboost.CatBoostPruningCallback",
    "وبتونا_ينتيجراتيون_كاتبوست_كاتبوست_كات_بوست_برونينج_رد_نداء_بعد_يتيراتيون": "optuna_integration.catboost.catboost.CatBoostPruningCallback.after_iteration",
    "وبتونا_ينتيجراتيون_كاتبوست_كاتبوست_كات_بوست_برونينج_رد_نداء_تشيك_برونيد": "optuna_integration.catboost.catboost.CatBoostPruningCallback.check_pruned",
    "وبتونا_ينتيجراتيون_كسجبوست_كسجبوست_XG_بوست_برونينج_رد_نداء": "optuna_integration.xgboost.xgboost.XGBoostPruningCallback",
    "وبتونا_ينتيجراتيون_كسجبوست_كسجبوست_XG_بوست_برونينج_رد_نداء_بعد_يتيراتيون": "optuna_integration.xgboost.xgboost.XGBoostPruningCallback.after_iteration",
    "وبتونا_ينتيجراتيون_كسجبوست_كسجبوست_XG_بوست_برونينج_رد_نداء_قبل_ترينينج": "optuna_integration.xgboost.xgboost.XGBoostPruningCallback.before_training",
    "وبتونا_ينتيجراتيون_كما_كما_بي_كما_سامبلير": "optuna_integration.cma.cma.PyCmaSampler",
    "وبتونا_ينتيجراتيون_كما_كما_بي_كما_سامبلير_بعد_تريال": "optuna_integration.cma.cma.PyCmaSampler.after_trial",
    "وبتونا_ينتيجراتيون_كما_كما_بي_كما_سامبلير_ريسيد_رنج": "optuna_integration.cma.cma.PyCmaSampler.reseed_rng",
    "وبتونا_ينتيجراتيون_كما_كما_بي_كما_سامبلير_عينة_ريلاتيف": "optuna_integration.cma.cma.PyCmaSampler.sample_relative",
    "وبتونا_ينتيجراتيون_كما_كما_بي_كما_سامبلير_عينة_ينديبيندينت": "optuna_integration.cma.cma.PyCmaSampler.sample_independent",
    "وبتونا_ينتيجراتيون_كما_كما_بي_كما_سامبلير_قبل_تريال": "optuna_integration.cma.cma.PyCmaSampler.before_trial",
    "وبتونا_ينتيجراتيون_كما_كما_بي_كما_سامبلير_ينفير_ريلاتيف_سيرتش_سباك": "optuna_integration.cma.cma.PyCmaSampler.infer_relative_search_space",
    "وبتونا_ينتيجراتيون_كوميت_كوميت_كوميت_رد_نداء": "optuna_integration.comet.comet.CometCallback",
    "وبتونا_ينتيجراتيون_كوميت_كوميت_كوميت_رد_نداء_تراك_ين_كوميت": "optuna_integration.comet.comet.CometCallback.track_in_comet",
    "وبتونا_ينتيجراتيون_كيراس_كيراس_كيراس_برونينج_رد_نداء": "optuna_integration.keras.keras.KerasPruningCallback",
    "وبتونا_ينتيجراتيون_كيراس_كيراس_كيراس_برونينج_رد_نداء_عند_يبوتش_نهاية": "optuna_integration.keras.keras.KerasPruningCallback.on_epoch_end",
    "وبتونا_ينتيجراتيون_ليغتجبم_ليغتجبم_ليغت_GBM_برونينج_رد_نداء": "optuna_integration.lightgbm.lightgbm.LightGBMPruningCallback",
    "وبتونا_ينتيجراتيون_ملفلو_ملفلو_M_لفلو_رد_نداء": "optuna_integration.mlflow.mlflow.MLflowCallback",
    "وبتونا_ينتيجراتيون_ملفلو_ملفلو_M_لفلو_رد_نداء_تراك_ين_ملفلو": "optuna_integration.mlflow.mlflow.MLflowCallback.track_in_mlflow",
    "وبتونا_ينتيجراتيون_واندب_واندب_ويغتس_اند_بياسيس_رد_نداء": "optuna_integration.wandb.wandb.WeightsAndBiasesCallback",
    "وبتونا_ينتيجراتيون_واندب_واندب_ويغتس_اند_بياسيس_رد_نداء_تراك_ين_واندب": "optuna_integration.wandb.wandb.WeightsAndBiasesCallback.track_in_wandb",
}

OPTUNA_INTEGRATION_CONSTS = {
    "وبتونا_ينتيجراتيون_بيتورتش_ديستريبوتيد_بيتورتش_ديستريبوتيد_TYPE_تشيكينج": "optuna_integration.pytorch_distributed.pytorch_distributed.TYPE_CHECKING",
    "وبتونا_ينتيجراتيون_تراكيو_تراكيو_TYPE_تشيكينج": "optuna_integration.trackio.trackio.TYPE_CHECKING",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_DEBUG": "optuna_integration.sklearn.sklearn.DEBUG",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_INFO": "optuna_integration.sklearn.sklearn.INFO",
    "وبتونا_ينتيجراتيون_سكليرن_سكليرن_وارنينج": "optuna_integration.sklearn.sklearn.WARNING",
    "وبتونا_ينتيجراتيون_ليغتجبم_ليغتجبم_TYPE_تشيكينج": "optuna_integration.lightgbm.lightgbm.TYPE_CHECKING",
    "وبتونا_ينتيجراتيون_ملفلو_ملفلو_RUN_ID_اتريبوت_KEY": "optuna_integration.mlflow.mlflow.RUN_ID_ATTRIBUTE_KEY",
    "وبتونا_ينتيجراتيون_ملفلو_ملفلو_TYPE_تشيكينج": "optuna_integration.mlflow.mlflow.TYPE_CHECKING",
    "وبتونا_ينتيجراتيون_واندب_واندب_TYPE_تشيكينج": "optuna_integration.wandb.wandb.TYPE_CHECKING",
}

IMPORT_MODULES = ['optuna_integration', 'optuna_integration.botorch.botorch', 'optuna_integration.catboost.catboost', 'optuna_integration.cma.cma', 'optuna_integration.comet.comet', 'optuna_integration.dask.dask', 'optuna_integration.fastaiv2.fastaiv2', 'optuna_integration.keras.keras', 'optuna_integration.lightgbm.lightgbm', 'optuna_integration.mlflow.mlflow', 'optuna_integration.pytorch_distributed.pytorch_distributed', 'optuna_integration.pytorch_ignite.pytorch_ignite', 'optuna_integration.pytorch_lightning.pytorch_lightning', 'optuna_integration.shap.shap', 'optuna_integration.sklearn.sklearn', 'optuna_integration.skorch.skorch', 'optuna_integration.tensorboard.tensorboard', 'optuna_integration.tensorflow.tensorflow', 'optuna_integration.tfkeras.tfkeras', 'optuna_integration.trackio.trackio', 'optuna_integration.wandb.wandb', 'optuna_integration.xgboost.xgboost']
IMPORT_CHECK = r"(?<![\w.])(?:optuna_integration)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

OPTUNA_INTEGRATION_HELP = [
    "# optuna_integration - مكتبة optuna_integration للغة APL",
]

_OPTUNA_INTEGRATION_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _optuna_integration_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in OPTUNA_INTEGRATION_CONSTS:
        return OPTUNA_INTEGRATION_CONSTS[word]
    if word in OPTUNA_INTEGRATION_FUNCS:
        return OPTUNA_INTEGRATION_FUNCS[word] + (open_paren or "")
    return match.group(0)


def OPTUNA_INTEGRATION_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _OPTUNA_INTEGRATION_TOKEN.sub(_optuna_integration_replace, text)
