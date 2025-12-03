from qlib.contrib.data.loader import Alpha158DL, Alpha360DL
from ...data.dataset.handler import DataHandlerLP
from ...data.dataset.processor import Processor
from ...utils import get_callable_kwargs
from ...data.dataset import processor as processor_module
from inspect import getfullargspec

def check_transform_proc(proc_l, fit_start_time, fit_end_time):
    new_l = []
    for p in proc_l:
        if not isinstance(p, Processor):
            klass, pkwargs = get_callable_kwargs(p, processor_module)
            args = getfullargspec(klass).args
            if "fit_start_time" in args and "fit_end_time" in args:
                assert (
                    fit_start_time is not None and fit_end_time is not None
                ), "Make sure `fit_start_time` and `fit_end_time` are not None."
                pkwargs.update(
                    {
                        "fit_start_time": fit_start_time,
                        "fit_end_time": fit_end_time,
                    }
                )
            proc_config = {"class": klass.__name__, "kwargs": pkwargs}
            if isinstance(p, dict) and "module_path" in p:
                proc_config["module_path"] = p["module_path"]
            new_l.append(proc_config)
        else:
            new_l.append(p)
    return new_l


_DEFAULT_LEARN_PROCESSORS = [
    {"class": "DropnaLabel"},
    {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}},
]
_DEFAULT_INFER_PROCESSORS = [
    {"class": "ProcessInf", "kwargs": {}},
    {"class": "ZScoreNorm", "kwargs": {}},
    {"class": "Fillna", "kwargs": {}},
]

class OurCustomFactor(DataHandlerLP):
    def __init__(
        self,
        instruments="csi300",
        start_time=None,
        end_time=None,
        freq="day",
        infer_processors=[],
        learn_processors=_DEFAULT_LEARN_PROCESSORS,
        fit_start_time=None,
        fit_end_time=None,
        process_type=DataHandlerLP.PTYPE_A,
        filter_pipe=None,
        inst_processors=None,
        **kwargs,
    ):
        infer_processors = infer_processors or []
        learn_processors = learn_processors or []

        data_loader = {
            "class": "QlibDataLoader",
            "kwargs": {
                "config": {
                    "feature": self.get_feature_config(),
                    "label": kwargs.pop("label", self.get_label_config()),
                },
                "filter_pipe": filter_pipe,
                "freq": freq,
                "inst_processors": inst_processors,
            },
        }
        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            data_loader=data_loader,
            infer_processors=infer_processors,
            learn_processors=learn_processors,
            process_type=process_type,
            **kwargs,
        )

    # ======== 下面写因子 ========
    def get_feature_config(self):
        """
        返回 (fields, names) 两个列表
        每条 fields 是 qlib 表达式，names 是对应列名
        """
        fields = []
        names  = []

        # 1. 原始价格比率（示例）
        fields += ["$close/$open", "$high/$low", "$volume/Ref($volume,1)"]
        names  += ["CLOSE_OPEN", "HIGH_LOW", "VOL_CHG"]

        # 2. 区间波动率（过去 20 日）
        fields += ["Std($close,20)/$close"]
        names += ["VOLAT_20"]

        # 3. 价格位置（RSV）
        fields += ["($close-Min($low,20))/(Max($high,20)-Min($low,20)+1e-12)"]
        names += ["RSV_20"]

        # 4. 乖离率（ROC）
        for w in [5, 10, 20]:
            fields += [f"Ref($close,{w})/$close - 1"]
            names += [f"ROC_{w}"]

        # 5. 量价相关性（10 日）
        fields += ["Corr($close, $volume, 10)"]
        names += ["PV_CORR_10"]

        # 6. 相对强弱指标（RSI 近似）
        fields += [
            "Sum(Greater($close-Ref($close,1),0),14)/(Sum(Abs($close-Ref($close,1)),14)+1e-12)"
        ]
        names += ["RSI_14"]

        # 7. 资金流向（Price × Volume 变化率）
        fields += ["($close* $volume)/Ref($close*$volume,1) - 1"]
        names += ["MOM_PV_1"]

        # 8. 连续上涨/下跌天数
        fields += ["Mean($close>Ref($close,1),5)"]  # 5 日内上涨天数占比
        names += ["WIN_5"]

        # 9. 布林带位置（20 日）
        fields += [
            "($close - Mean($close,20))/(Std($close,20)+1e-12)"
        ]
        names += ["BB_POS_20"]

        # 10. 简单移动平均偏离
        windows = [5, 10, 20]
        for w in windows:
            fields += [f"Mean($close,{w})/$close"]
            names  += [f"MA_{w}"]

        # 11. 过去 5 天收益率
        for i in range(1, 6):
            fields += [f"Ref($close,-{i})/Ref($close,-{i+1}) - 1"]
            names  += [f"RET_{i}d"]

        # 12. 成交量移动平均
        for w in [5, 10]:
            fields += [f"Mean($volume,{w})/($volume+1e-12)"]
            names  += [f"VMA_{w}"]



        return fields, names

    # ======== label 沿用 Alpha158 ========
    def get_label_config(self):
        return ["Ref($close, -2)/Ref($close, -1) - 1"], ["LABEL0"]