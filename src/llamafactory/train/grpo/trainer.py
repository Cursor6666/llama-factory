# Copyright 2025 the LlamaFactory team.
#
# This code implements GRPO Trainer based on PPO and TRL.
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

import math
import torch
import torch.nn.functional as F
from typing import TYPE_CHECKING, Any, Optional
from tqdm import tqdm
from transformers import Trainer, GenerationConfig
from trl import PPOConfig
from trl.core import logprobs_from_logits
from trl.models.utils import unwrap_model_for_generation

from ...extras import logging
from ...extras.misc import AverageMeter, get_current_device, get_logits_processor
from ..callbacks import FixValueHeadModelCallback, SaveProcessorCallback


if TYPE_CHECKING:
    from datasets import Dataset
    from transformers import (
        DataCollatorWithPadding,
        PreTrainedTokenizer,
        ProcessorMixin,
        Seq2SeqTrainingArguments,
        TrainerCallback,
    )
    from trl import AutoModelForCausalLMWithValueHead

    from ...hparams import FinetuningArguments, GeneratingArguments, ModelArguments


logger = logging.get_logger(__name__)


class CustomGRPOTrainer(Trainer):
    """
    GRPO (Group Relative Policy Optimization) Trainer
    
    核心特点:
    1. 为每个 prompt 生成多个候选回答 (group_size)
    2. 使用模型自身的 value head 预测奖励
    3. 在 group 内使用相对优势函数 (relative advantage)
    4. 使用 PPO-style 的梯度更新
    """

    def __init__(
        self,
        model_args: "ModelArguments",
        training_args: "Seq2SeqTrainingArguments",
        finetuning_args: "FinetuningArguments",
        generating_args: "GeneratingArguments",
        callbacks: Optional[list["TrainerCallback"]],
        model: "AutoModelForCausalLMWithValueHead",
        ref_model: Optional["AutoModelForCausalLMWithValueHead"],
        tokenizer: "PreTrainedTokenizer",
        processor: Optional["ProcessorMixin"],
        data_collator: "DataCollatorWithPadding",
        train_dataset: Optional["Dataset"] = None,
        eval_dataset: Optional["Dataset"] = None,
    ) -> None:
        # GRPO 配置
        self.group_size = finetuning_args.grpo_group_size  # 每个 prompt 生成的候选数量
        self.kl_coef = finetuning_args.ppo_target  # KL 散度系数
        self.clip_range = 0.2  # PPO clip range
        self.value_clip_range = 0.2  # Value function clip range
        
        # 初始化基类
        super().__init__(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            callbacks=callbacks,
        )
        
        self.model_args = model_args
        self.finetuning_args = finetuning_args
        self.generating_args = generating_args
        self.ref_model = ref_model
        self.processor = processor
        
        # 生成配置
        self.generation_config = GenerationConfig(
            max_new_tokens=generating_args.max_new_tokens,
            temperature=generating_args.temperature,
            top_k=generating_args.top_k,
            top_p=generating_args.top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        
        # 添加回调
        self.add_callback(FixValueHeadModelCallback)
        if processor is not None:
            self.add_callback(SaveProcessorCallback)
        
        # 统计信息
        self.state.global_step = 0
        self.log_buffer = {
            "loss": AverageMeter(),
            "reward": AverageMeter(),
            "advantage": AverageMeter(),
            "kl": AverageMeter(),
        }

    def grpo_train(self, resume_from_checkpoint: Optional[str] = None) -> None:
        """GRPO 训练主循环"""
        logger.info("***** Running GRPO training *****")
        logger.info(f"  Num examples = {len(self.train_dataset)}")
        logger.info(f"  Num Epochs = {self.args.num_train_epochs}")
        logger.info(f"  Group size = {self.group_size}")
        logger.info(f"  Batch size = {self.args.per_device_train_batch_size}")
        
        dataloader = self.get_train_dataloader()
        total_steps = len(dataloader) * self.args.num_train_epochs
        
        self.model.train()
        if self.ref_model is not None:
            self.ref_model.eval()
        
        for epoch in range(int(self.args.num_train_epochs)):
            for step, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch}")):
                # 1. 生成多个候选回答
                queries, responses, rewards, old_logprobs, values = self._generate_and_score(batch)
                
                # 2. 计算优势函数 (group-wise relative advantage)
                advantages = self._compute_group_advantages(rewards, values)
                
                # 3. PPO 更新
                stats = self._ppo_update(queries, responses, old_logprobs, advantages, rewards)
                
                # 4. 更新日志
                self._update_logs(stats)
                
                # 5. 定期保存和日志
                self.state.global_step += 1
                if self.state.global_step % self.args.logging_steps == 0:
                    self._log_stats()
                
                if self.state.global_step % self.args.save_steps == 0:
                    self.save_model()

    def _generate_and_score(self, batch: dict[str, torch.Tensor]) -> tuple:
        """
        为每个 prompt 生成多个候选回答并评分
        
        Returns:
            queries: 输入 prompts
            responses: 生成的回答
            rewards: 奖励分数
            old_logprobs: 旧策略的 log probabilities
            values: value function 的预测值
        """
        queries = batch["input_ids"].to(get_current_device())
        batch_size = queries.shape[0]
        
        # 为每个 query 重复 group_size 次
        queries_expanded = queries.repeat_interleave(self.group_size, dim=0)
        
        # 生成回答
        with torch.no_grad():
            with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
                generation_output = unwrapped_model.generate(
                    input_ids=queries_expanded,
                    attention_mask=batch["attention_mask"].repeat_interleave(self.group_size, dim=0).to(get_current_device()),
                    generation_config=self.generation_config,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
        
        responses = generation_output.sequences[:, queries.shape[1]:]
        
        # 计算 log probabilities 和 values
        with torch.no_grad():
            full_sequences = generation_output.sequences
            outputs = self.model(
                input_ids=full_sequences,
                attention_mask=torch.ones_like(full_sequences),
                return_dict=True,
            )
            
            logits = outputs.logits[:, queries.shape[1]-1:-1, :]
            values = outputs.value[:, queries.shape[1]-1:-1].squeeze(-1)
            
            old_logprobs = logprobs_from_logits(logits, responses)
        
        # 使用 value head 预测奖励 (取最后一个 token 的 value)
        rewards = values[:, -1].cpu()
        
        # Reshape 为 (batch_size, group_size, ...)
        responses = responses.view(batch_size, self.group_size, -1)
        old_logprobs = old_logprobs.view(batch_size, self.group_size, -1)
        values = values.view(batch_size, self.group_size, -1)
        rewards = rewards.view(batch_size, self.group_size)
        
        return queries, responses, rewards, old_logprobs, values

    def _compute_group_advantages(
        self, 
        rewards: torch.Tensor,  # (batch_size, group_size)
        values: torch.Tensor,   # (batch_size, group_size, seq_len)
    ) -> torch.Tensor:
        """
        计算 group-wise 相对优势函数
        
        GRPO 的关键创新: 使用 group 内的平均奖励作为 baseline
        Advantage = Reward - mean(Rewards in group)
        """
        # 计算每个 group 的平均奖励作为 baseline
        baseline = rewards.mean(dim=1, keepdim=True)  # (batch_size, 1)
        
        # 计算相对优势
        advantages = rewards - baseline  # (batch_size, group_size)
        
        # 标准化优势 (可选)
        if self.finetuning_args.ppo_whiten_rewards:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages

    def _ppo_update(
        self,
        queries: torch.Tensor,
        responses: torch.Tensor,
        old_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        rewards: torch.Tensor,
    ) -> dict[str, float]:
        """PPO-style 策略更新"""
        batch_size, group_size = responses.shape[:2]
        
        # Flatten batch
        queries_flat = queries.repeat_interleave(group_size, dim=0)
        responses_flat = responses.view(-1, responses.shape[-1])
        old_logprobs_flat = old_logprobs.view(-1, old_logprobs.shape[-1])
        advantages_flat = advantages.view(-1, 1).expand_as(old_logprobs_flat)
        
        # Forward pass
        full_sequences = torch.cat([queries_flat, responses_flat], dim=1)
        outputs = self.model(
            input_ids=full_sequences,
            attention_mask=torch.ones_like(full_sequences),
            return_dict=True,
        )
        
        logits = outputs.logits[:, queries_flat.shape[1]-1:-1, :]
        new_logprobs = logprobs_from_logits(logits, responses_flat)
        
        # 计算 ratio 和 clipped objective
        ratio = torch.exp(new_logprobs - old_logprobs_flat)
        clipped_ratio = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range)
        
        policy_loss = -torch.min(ratio * advantages_flat, clipped_ratio * advantages_flat).mean()
        
        # KL 散度 (如果有参考模型)
        if self.ref_model is not None:
            with torch.no_grad():
                ref_outputs = self.ref_model(
                    input_ids=full_sequences,
                    attention_mask=torch.ones_like(full_sequences),
                    return_dict=True,
                )
                ref_logits = ref_outputs.logits[:, queries_flat.shape[1]-1:-1, :]
                ref_logprobs = logprobs_from_logits(ref_logits, responses_flat)
            
            kl_div = (new_logprobs - ref_logprobs).mean()
            loss = policy_loss + self.kl_coef * kl_div
        else:
            kl_div = torch.tensor(0.0)
            loss = policy_loss
        
        # 反向传播
        self.accelerator.backward(loss)
        
        if self.state.global_step % self.args.gradient_accumulation_steps == 0:
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()
        
        return {
            "loss": loss.item(),
            "policy_loss": policy_loss.item(),
            "kl": kl_div.item(),
            "reward": rewards.mean().item(),
            "advantage": advantages.mean().item(),
        }

    def _update_logs(self, stats: dict[str, float]) -> None:
        """更新日志缓冲"""
        for key, value in stats.items():
            if key in self.log_buffer:
                self.log_buffer[key].update(value)

    def _log_stats(self) -> None:
        """记录统计信息"""
        logs = {key: meter.avg for key, meter in self.log_buffer.items()}
        logs["step"] = self.state.global_step
        
        self.log(logs)
        
        # 重置缓冲
        for meter in self.log_buffer.values():
            meter.reset()
