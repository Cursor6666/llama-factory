# Copyright 2025 the LlamaFactory team.
#
# This code implements GRPO (Group Relative Policy Optimization) based on the TRL library.
# Reference: https://arxiv.org/abs/2402.03300
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import TYPE_CHECKING, Optional

from ...data import MultiModalDataCollatorForSeq2Seq, get_dataset, get_template_and_fix_tokenizer
from ...extras.ploting import plot_loss
from ...model import load_model, load_tokenizer
from ..callbacks import fix_valuehead_checkpoint
from ..trainer_utils import create_ref_model
from .trainer import CustomGRPOTrainer


if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments


def run_grpo(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    """
    GRPO (Group Relative Policy Optimization) 训练流程
    
    GRPO 的核心思想:
    1. 对每个 prompt 生成多个 response (group)
    2. 使用奖励模型对这些 response 进行评分
    3. 在同一个 group 内使用相对排名进行优化
    4. 不需要单独的 reference model (使用 group 内的平均作为 baseline)
    """
    # 加载 tokenizer 和模板
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    
    # 加载数据集 (GRPO 使用普通的 SFT 数据集)
    dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    
    # 加载模型 (带 value head 用于奖励预测)
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train, add_valuehead=True)

    # 设置左填充用于生成
    tokenizer.padding_side = "left"
    data_collator = MultiModalDataCollatorForSeq2Seq(template=template, model=model, **tokenizer_module)

    # 创建参考模型 (可选，GRPO 也可以不使用参考模型)
    if finetuning_args.use_ref_model:
        ref_model = create_ref_model(model_args, finetuning_args, add_valuehead=True)
    else:
        ref_model = None

    # 初始化 GRPO Trainer
    grpo_trainer = CustomGRPOTrainer(
        model_args=model_args,
        training_args=training_args,
        finetuning_args=finetuning_args,
        generating_args=generating_args,
        callbacks=callbacks,
        model=model,
        ref_model=ref_model,
        data_collator=data_collator,
        **dataset_module,
        **tokenizer_module,
    )

    # 训练
    if training_args.do_train:
        grpo_trainer.grpo_train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        grpo_trainer.save_model()
        if training_args.should_save:
            fix_valuehead_checkpoint(model, training_args.output_dir, training_args.save_safetensors)

        grpo_trainer.save_state()
        if grpo_trainer.is_world_process_zero() and finetuning_args.plot_loss:
            plot_loss(training_args.output_dir, keys=["loss", "reward", "advantage"])
