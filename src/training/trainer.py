"""
Training loop for both models
"""

import os
import time
from collections import deque
from typing import Dict, Optional

import torch
import torch.nn as nn
from humanfriendly import format_timespan
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


class Trainer:
    """Generic trainer for language models"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        device: str = "cuda"
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["training"]["learning_rate"],
            weight_decay=config["optimizer"]["weight_decay"],
            betas=config["optimizer"]["betas"]
        )
        
        # Learning rate scheduler
        self.scheduler = self.get_lr_scheduler()
        
        # Logging
        log_dir = os.path.join(config["logging"]["log_dir"], config["model"]["name"])
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir) if config["logging"]["use_tensorboard"] else None
        
        # Training state
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.step_times = deque(maxlen=100)
        
    def get_lr_scheduler(self):
        """Warmup + cosine decay scheduler"""
        warmup_steps = self.config["training"]["warmup_steps"]
        max_steps = self.config["training"]["max_steps"]
        
        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            progress = (step - warmup_steps) / (max_steps - warmup_steps)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))
        
        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def train_step(self, batch) -> Dict:
        """Single training step"""
        self.model.train()
        
        inputs, targets = batch
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        
        # Forward pass
        outputs = self.model(inputs, targets)
        loss = outputs["loss"]
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config["training"]["gradient_clip"]
        )
        
        self.optimizer.step()
        self.scheduler.step()
        
        # Metrics
        metrics = {"loss": loss.item()}
        if "loss_dict" in outputs:
            metrics.update({k: v.item() for k, v in outputs["loss_dict"].items()})
        
        return metrics
    
    @torch.no_grad()
    def eval_step(self, batch) -> Dict:
        """Single evaluation step"""
        self.model.eval()
        
        inputs, targets = batch
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        
        outputs = self.model(inputs, targets)
        loss = outputs["loss"]
        
        return {"loss": loss.item()}
    
    @torch.no_grad()
    def evaluate(self) -> float:
        """Evaluate on validation set"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        for batch in self.val_loader:
            metrics = self.eval_step(batch)
            total_loss += metrics["loss"]
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def train(self):
        """Main training loop"""
        print(f"\nStarting training for {self.config['model']['name']}")
        print(f"Total steps: {self.config['training']['max_steps']}")
        print(f"Eval interval: {self.config['training']['eval_interval']}")
        print(f"Device: {self.device}\n")
        
        self.global_step = 0
        train_iter = iter(self.train_loader)
        
        pbar = tqdm(total=self.config["training"]["max_steps"], desc="Training")
        
        while self.global_step < self.config["training"]["max_steps"]:
            # Get batch
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                batch = next(train_iter)
            
            # Train step
            start_time = time.time()
            metrics = self.train_step(batch)
            step_time = time.time() - start_time
            self.step_times.append(step_time)
            
            self.global_step += 1
            steps_remaining = self.config["training"]["max_steps"] - self.global_step
            avg_step_time = sum(self.step_times) / len(self.step_times) if self.step_times else step_time
            eta_seconds = max(0.0, steps_remaining * avg_step_time)
            eta_str = format_timespan(eta_seconds)
            
            # Logging
            if self.global_step % self.config["logging"]["print_interval"] == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                pbar.set_postfix({
                    "loss": f"{metrics['loss']:.4f}",
                    "lr": f"{lr:.2e}",
                    "time": f"{step_time:.3f}s",
                    "eta": eta_str,
                })
                
                if self.writer:
                    self.writer.add_scalar("train/loss", metrics["loss"], self.global_step)
                    self.writer.add_scalar("train/lr", lr, self.global_step)
                    for k, v in metrics.items():
                        if k != "loss":
                            self.writer.add_scalar(f"train/{k}", v, self.global_step)
            
            # Evaluation
            if self.global_step % self.config["training"]["eval_interval"] == 0:
                val_loss = self.evaluate()
                print(f"\nStep {self.global_step}: val_loss = {val_loss:.4f}")
                
                if self.writer:
                    self.writer.add_scalar("val/loss", val_loss, self.global_step)
                
                # Save best model
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint("best_model.pt")
                    print(f"New best model saved! (val_loss: {val_loss:.4f})")
            
            # Save checkpoint
            if self.global_step % self.config["training"]["save_interval"] == 0:
                self.save_checkpoint(f"checkpoint_step_{self.global_step}.pt")
            
            pbar.update(1)
        
        pbar.close()
        print("\nTraining complete!")
        
        # Final evaluation
        final_val_loss = self.evaluate()
        print(f"Final validation loss: {final_val_loss:.4f}")
        
        if self.writer:
            self.writer.close()
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        save_dir = os.path.join(self.config["logging"]["log_dir"], self.config["model"]["name"])
        os.makedirs(save_dir, exist_ok=True)
        
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "config": self.config,
        }
        
        torch.save(checkpoint, os.path.join(save_dir, filename))
    
    def load_checkpoint(self, filename: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filename, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]
        print(f"Checkpoint loaded from {filename}")
