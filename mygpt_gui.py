import argparse
import os
import random
import re
import sys
import threading
import time
import warnings
from queue import Empty, Queue

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import customtkinter as ctk
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from model.model_lora import apply_lora, load_lora
from model.model_mygpt import MyGPTConfig, MyGPTForCausalLM
from trainer.trainer_utils import setup_seed

warnings.filterwarnings('ignore')

APP_TITLE = "My_GPT"
SYSTEM_PROMPT = "你是mygpt，一个乐于助人、知识渊博的AI助手。你的名字是菲菲菲非常美丽的大巨兔12138。请用完整且友好的方式回答用户问题。"
FONT_FAMILY = "Microsoft YaHei UI"
TITLE_FONT = (FONT_FAMILY, 30, "bold")
LOGO_FONT = (FONT_FAMILY, 34, "bold")
BODY_FONT = (FONT_FAMILY, 16)
BUTTON_FONT = (FONT_FAMILY, 16, "bold")
SMALL_FONT = (FONT_FAMILY, 13)
SMALL_BOLD_FONT = (FONT_FAMILY, 13, "bold")
STATUS_FONT = (FONT_FAMILY, 15, "bold")
BASE_WEIGHT_SUFFIX = "_768.pth"
COLOR_BG = "#FFF8DE"
COLOR_PANEL = "#FFF0B3"
COLOR_SIDEBAR = "#FFD85C"
COLOR_CARD = "#FFF6C9"
COLOR_USER = "#FFE07A"
COLOR_ASSISTANT = "#FFFFFF"
COLOR_ACCENT = "#FFB703"
COLOR_ACCENT_HOVER = "#FF9F1C"
COLOR_DARK = "#4A3200"
COLOR_TEXT = "#2B2100"
COLOR_MUTED = "#8A6700"


def list_weights(save_dir):
    if not os.path.isdir(save_dir):
        return ["full_sft"], ["None"]
    names = [name[:-len(BASE_WEIGHT_SUFFIX)] for name in os.listdir(save_dir) if name.endswith(BASE_WEIGHT_SUFFIX)]
    base_weights = sorted(name for name in names if not name.startswith("lora_")) or ["full_sft"]
    lora_weights = ["None"] + sorted(name for name in names if name.startswith("lora_"))
    return base_weights, lora_weights


def normalize_response_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]*([，。！？；：、,.!?;:）】》])", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class ModelRunner:
    def __init__(self, args):
        self.args = args
        self.device = args.device
        self.model = None
        self.tokenizer = None

    def unload(self):
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, weight=None, lora_weight=None):
        self.unload()
        if weight is not None:
            self.args.weight = weight
        if lora_weight is not None:
            self.args.lora_weight = lora_weight
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.load_from)
        if os.path.basename(os.path.normpath(self.args.load_from)) == "model":
            self.model = MyGPTForCausalLM(MyGPTConfig(
                hidden_size=self.args.hidden_size,
                num_hidden_layers=self.args.num_hidden_layers,
                use_moe=bool(self.args.use_moe),
                inference_rope_scaling=self.args.inference_rope_scaling
            ))
            moe_suffix = '_moe' if self.args.use_moe else ''
            checkpoint_path = os.path.join(self.args.save_dir, f'{self.args.weight}_{self.args.hidden_size}{moe_suffix}.pth')
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device), strict=True)
            if self.args.lora_weight != 'None':
                apply_lora(self.model)
                load_lora(self.model, os.path.join(self.args.save_dir, f'{self.args.lora_weight}_{self.args.hidden_size}.pth'))
        else:
            self.model = AutoModelForCausalLM.from_pretrained(self.args.load_from, trust_remote_code=True)
        self.model = self.model.half().eval().to(self.device)
        return self

    def stream_answer(self, conversation, max_new_tokens, temperature, top_p, top_k, repetition_penalty, no_repeat_ngram_size):
        setup_seed(random.randint(0, 31415926))
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + conversation
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_kwargs = {
            "input_ids": inputs.input_ids,
            "attention_mask": inputs.attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "streamer": streamer,
        }
        threading.Thread(target=self.model.generate, kwargs=generation_kwargs, daemon=True).start()
        for text in streamer:
            yield text


class MyGPTDesktopApp(ctk.CTk):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.runner = ModelRunner(args)
        self.base_weights, self.lora_weights = list_weights(args.save_dir)
        if args.weight not in self.base_weights:
            args.weight = self.base_weights[0]
        if args.lora_weight not in self.lora_weights:
            args.lora_weight = "None"
        self.conversation = []
        self.streaming = False
        self.model_loading = True
        self.response_queue = Queue()
        self.current_answer = ""
        self.current_bubble = None
        self.input_height = 68
        self.input_resize_job = None

        self.configure_window()
        self.build_layout()
        threading.Thread(target=self.load_model, daemon=True).start()
        self.after(80, self.drain_queue)

    def configure_window(self):
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")
        self.title(APP_TITLE)
        self.geometry("1080x720")
        self.minsize(1260, 620)
        self.configure(fg_color=COLOR_BG)

    def build_layout(self):
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.sidebar = ctk.CTkScrollableFrame(
            self,
            width=270,
            corner_radius=0,
            fg_color=COLOR_SIDEBAR,
            scrollbar_button_color=COLOR_DARK,
            scrollbar_button_hover_color=COLOR_ACCENT_HOVER,
        )
        self.sidebar.grid(row=0, column=0, sticky="nsew")

        self.mascot = ctk.CTkLabel(self.sidebar, text="◕ᴗ◕", width=76, height=76, fg_color=COLOR_CARD, corner_radius=38, font=ctk.CTkFont(family=FONT_FAMILY, size=26, weight="bold"), text_color=COLOR_DARK)
        self.mascot.pack(anchor="w", padx=24, pady=(22, 8))
        self.logo = ctk.CTkLabel(self.sidebar, text="My_GPT", font=ctk.CTkFont(family=FONT_FAMILY, size=34, weight="bold"), text_color=COLOR_DARK)
        self.logo.pack(anchor="w", padx=24, pady=(0, 2))
        self.subtitle = ctk.CTkLabel(self.sidebar, text="本地智能对话系统", font=ctk.CTkFont(family=FONT_FAMILY, size=14), text_color=COLOR_MUTED)
        self.subtitle.pack(anchor="w", padx=24, pady=(0, 14))

        self.status_card = ctk.CTkFrame(self.sidebar, fg_color=COLOR_CARD, corner_radius=28)
        self.status_card.pack(fill="x", padx=18, pady=(0, 12))
        self.status_label = ctk.CTkLabel(self.status_card, text="正在加载模型...", font=ctk.CTkFont(family=FONT_FAMILY, size=15, weight="bold"), text_color=COLOR_DARK)
        self.status_label.pack(anchor="w", padx=16, pady=(12, 3))
        self.device_label = ctk.CTkLabel(self.status_card, text=f"设备：{self.args.device}", font=ctk.CTkFont(family=FONT_FAMILY, size=12), text_color=COLOR_MUTED)
        self.device_label.pack(anchor="w", padx=16, pady=(0, 12))

        self.weight_menu = self.add_option_menu("基础权重", self.args.weight, self.base_weights, self.reload_selected_model)
        self.lora_menu = self.add_option_menu("LoRA适配", self.args.lora_weight, self.lora_weights, self.reload_selected_model)

        self.max_tokens = ctk.IntVar(value=self.args.max_new_tokens)
        self.temperature = ctk.DoubleVar(value=self.args.temperature)
        self.top_p = ctk.DoubleVar(value=self.args.top_p)
        self.top_k = ctk.IntVar(value=self.args.top_k)
        self.repetition_penalty = ctk.DoubleVar(value=self.args.repetition_penalty)
        self.add_slider("回复长度", self.max_tokens, 64, 2048)
        self.add_slider("创造性", self.temperature, 0.4, 1.1)
        self.add_slider("聚焦度", self.top_p, 0.5, 1.0)
        self.add_slider("减少重复", self.repetition_penalty, 1.0, 1.35)
        self.add_slider("候选范围", self.top_k, 10, 100)

        self.clear_button = ctk.CTkButton(
            self.sidebar,
            text="开启新对话",
            height=46,
            corner_radius=22,
            fg_color=COLOR_DARK,
            hover_color=COLOR_ACCENT_HOVER,
            text_color=COLOR_BG,
            font=ctk.CTkFont(family=FONT_FAMILY, size=15, weight="bold"),
            command=self.clear_chat,
        )
        self.clear_button.pack(fill="x", padx=18, pady=(14, 12))

        self.main = ctk.CTkFrame(self, fg_color=COLOR_BG, corner_radius=0)
        self.main.grid(row=0, column=1, sticky="nsew")
        self.main.grid_columnconfigure(0, weight=1)
        self.main.grid_rowconfigure(1, weight=1)

        self.header = ctk.CTkFrame(self.main, fg_color=COLOR_BG, corner_radius=0)
        self.header.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 12))
        self.header.grid_columnconfigure(0, weight=1)
        self.title_label = ctk.CTkLabel(self.header, text="My_GPT 对话助手", font=ctk.CTkFont(family=FONT_FAMILY, size=30, weight="bold"), text_color=COLOR_TEXT)
        self.title_label.grid(row=0, column=0, sticky="w")
        self.tip_label = ctk.CTkLabel(self.header, text="选择权重后即可开始本地推理", font=ctk.CTkFont(family=FONT_FAMILY, size=14), text_color=COLOR_MUTED)
        self.tip_label.grid(row=1, column=0, sticky="w", pady=(4, 0))

        self.chat_panel = ctk.CTkScrollableFrame(self.main, fg_color=COLOR_PANEL, corner_radius=34, scrollbar_button_color=COLOR_ACCENT, scrollbar_button_hover_color=COLOR_ACCENT_HOVER)
        self.chat_panel.grid(row=1, column=0, sticky="nsew", padx=28, pady=(0, 14))
        self.chat_panel.grid_columnconfigure(0, weight=1)

        self.input_bar = ctk.CTkFrame(self.main, fg_color=COLOR_BG, corner_radius=0)
        self.input_bar.grid(row=2, column=0, sticky="ew", padx=28, pady=(0, 24))
        self.input_bar.grid_columnconfigure(0, weight=1)
        self.input_box = ctk.CTkTextbox(self.input_bar, height=68, fg_color=COLOR_ASSISTANT, border_width=3, border_color=COLOR_ACCENT, corner_radius=30, text_color=COLOR_TEXT, font=ctk.CTkFont(family=FONT_FAMILY, size=16), wrap="word")
        self.input_box.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        self.input_box.bind("<Control-Return>", lambda event: self.send_message())
        self.input_box.bind("<KeyRelease>", lambda event: self.schedule_input_resize())
        self.send_button = ctk.CTkButton(self.input_bar, text="发送", width=112, height=64, corner_radius=30, fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER, text_color=COLOR_TEXT, font=ctk.CTkFont(family=FONT_FAMILY, size=16, weight="bold"), command=self.send_message)
        self.send_button.grid(row=0, column=1, sticky="e")

        self.add_welcome_message()

    def add_option_menu(self, label, value, values, command):
        frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame.pack(fill="x", padx=20, pady=5)
        ctk.CTkLabel(frame, text=label, font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"), text_color=COLOR_DARK).pack(anchor="w")
        menu = ctk.CTkOptionMenu(
            frame,
            values=values,
            command=command,
            height=34,
            corner_radius=16,
            fg_color=COLOR_CARD,
            button_color=COLOR_DARK,
            button_hover_color=COLOR_ACCENT_HOVER,
            text_color=COLOR_TEXT,
            font=ctk.CTkFont(family=FONT_FAMILY, size=13),
            dropdown_font=ctk.CTkFont(family=FONT_FAMILY, size=13),
        )
        menu.set(value)
        menu.pack(fill="x", pady=(5, 0))
        return menu

    def add_slider(self, label, variable, from_, to):
        frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame.pack(fill="x", padx=20, pady=5)
        ctk.CTkLabel(frame, text=label, font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"), text_color=COLOR_DARK).pack(anchor="w")
        slider = ctk.CTkSlider(frame, from_=from_, to=to, variable=variable, button_color=COLOR_DARK, progress_color=COLOR_CARD, button_hover_color=COLOR_ACCENT_HOVER)
        slider.pack(fill="x", pady=(5, 0))

    def schedule_input_resize(self):
        if self.input_resize_job is not None:
            self.after_cancel(self.input_resize_job)
        self.input_resize_job = self.after(80, self.adjust_input_height)

    def adjust_input_height(self):
        self.input_resize_job = None
        text = self.input_box.get("1.0", "end-1c")
        lines = 1
        for line in text.split("\n"):
            lines += max(len(line) // 62, 0)
        lines += text.count("\n")
        height = max(68, min(178, 48 + lines * 28))
        if abs(height - self.input_height) >= 18:
            self.input_height = height
            self.input_box.configure(height=height)

    def reset_input_height(self):
        self.input_height = 68
        self.input_box.configure(height=68)

    def add_welcome_message(self):
        welcome = "欢迎使用 My_GPT。请选择权重后输入问题，系统将在本地生成回复。"
        self.add_bubble(welcome, role="assistant")

    def load_model(self):
        try:
            self.runner.load(self.args.weight, self.args.lora_weight)
            self.response_queue.put(("status", f"模型已就绪 · {self.args.weight}"))
        except Exception as exc:
            self.response_queue.put(("error", f"模型加载失败：{exc}"))

    def reload_selected_model(self, _=None):
        if self.streaming or self.model_loading:
            return
        self.model_loading = True
        self.args.weight = self.weight_menu.get()
        self.args.lora_weight = self.lora_menu.get()
        self.current_answer = ""
        self.current_bubble = None
        self.status_label.configure(text="正在切换权重...")
        self.send_button.configure(state="disabled", text="加载中")
        self.input_box.delete("1.0", "end")
        self.reset_input_height()
        self.conversation.clear()
        for child in self.chat_panel.winfo_children():
            child.destroy()
        self.add_welcome_message()
        threading.Thread(target=self.load_model, daemon=True).start()

    def send_message(self):
        if self.streaming or self.model_loading:
            return
        text = self.input_box.get("1.0", "end").strip()
        if not text:
            return
        self.input_box.delete("1.0", "end")
        self.reset_input_height()
        self.add_bubble(normalize_response_text(text), role="user")
        self.conversation.append({"role": "user", "content": text})
        self.current_answer = ""
        self.current_bubble = self.add_bubble("正在思考...", role="assistant")
        self.streaming = True
        self.send_button.configure(state="disabled", text="生成中")
        threading.Thread(target=self.generate_answer, daemon=True).start()

    def generate_answer(self):
        try:
            start = time.time()
            for piece in self.runner.stream_answer(
                self.conversation,
                max_new_tokens=int(self.max_tokens.get()),
                temperature=float(self.temperature.get()),
                top_p=float(self.top_p.get()),
                top_k=int(self.top_k.get()),
                repetition_penalty=float(self.repetition_penalty.get()),
                no_repeat_ngram_size=self.args.no_repeat_ngram_size,
            ):
                self.response_queue.put(("token", piece))
            self.response_queue.put(("done", time.time() - start))
        except Exception as exc:
            self.response_queue.put(("error", f"生成失败：{exc}"))

    def add_bubble(self, text, role):
        row = len(self.chat_panel.winfo_children())
        wrapper = ctk.CTkFrame(self.chat_panel, fg_color="transparent")
        wrapper.grid(row=row, column=0, sticky="ew", padx=18, pady=10)
        wrapper.grid_columnconfigure(0, weight=1)
        is_user = role == "user"
        bubble = ctk.CTkFrame(
            wrapper,
            width=660,
            fg_color=COLOR_USER if is_user else COLOR_ASSISTANT,
            corner_radius=22,
        )
        bubble.grid(row=0, column=0, sticky="e" if is_user else "w", padx=(110, 0) if is_user else (0, 110))
        label = ctk.CTkLabel(
            bubble,
            text=text,
            fg_color="transparent",
            text_color=COLOR_TEXT,
            font=ctk.CTkFont(family=FONT_FAMILY, size=16),
            justify="left",
            anchor="w",
            wraplength=590,
        )
        label.pack(fill="both", expand=True, padx=34, pady=24)
        bubble.label = label
        self.fit_bubble_width(bubble)
        return bubble

    def fit_bubble_width(self, bubble):
        bubble.update_idletasks()
        bubble.configure(width=min(660, bubble.label.winfo_reqwidth() + 68))

    def update_bubble(self, bubble, text):
        bubble.label.configure(text=text)
        self.fit_bubble_width(bubble)
        self.chat_panel._parent_canvas.yview_moveto(1.0)

    def drain_queue(self):
        try:
            while True:
                event, payload = self.response_queue.get_nowait()
                if event == "status":
                    self.model_loading = False
                    lora_text = "" if self.args.lora_weight == "None" else f" + {self.args.lora_weight}"
                    self.status_label.configure(text=f"{payload}{lora_text}")
                    self.send_button.configure(state="normal", text="发送")
                elif event == "token":
                    self.current_answer += payload
                    display_answer = normalize_response_text(self.current_answer) or "正在思考..."
                    self.update_bubble(self.current_bubble, display_answer)
                elif event == "done":
                    answer = normalize_response_text(self.current_answer) or "我暂时没有生成有效回复。"
                    self.conversation.append({"role": "assistant", "content": answer})
                    self.update_bubble(self.current_bubble, answer)
                    self.status_label.configure(text=f"生成完成 · {payload:.1f}s")
                    self.streaming = False
                    self.send_button.configure(state="normal", text="发送")
                elif event == "error":
                    self.model_loading = False
                    target = self.current_bubble or self.add_bubble("", role="assistant")
                    self.update_bubble(target, payload)
                    self.status_label.configure(text="出现错误")
                    self.streaming = False
                    self.send_button.configure(state="normal", text="发送")
        except Empty:
            pass
        self.after(80, self.drain_queue)

    def clear_chat(self):
        if self.streaming:
            return
        self.conversation.clear()
        for child in self.chat_panel.winfo_children():
            child.destroy()
        self.add_welcome_message()
        self.status_label.configure(text="已开启新对话")


def parse_args():
    root_dir = os.path.abspath(os.path.dirname(__file__))
    parser = argparse.ArgumentParser(description="MyGPT CustomTkinter 桌面聊天端")
    parser.add_argument('--load_from', default=os.path.join(root_dir, 'model'), type=str, help="模型加载路径")
    parser.add_argument('--save_dir', default=os.path.join(root_dir, 'weights'), type=str, help="模型权重目录")
    parser.add_argument('--weight', default='full_sft', type=str, help="权重名称前缀（pretrain, full_sft）")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA权重名称，None表示不使用")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="启用RoPE位置编码外推")
    parser.add_argument('--max_new_tokens', default=384, type=int, help="最大生成长度")
    parser.add_argument('--temperature', default=0.72, type=float, help="生成温度")
    parser.add_argument('--top_p', default=0.82, type=float, help="nucleus采样阈值")
    parser.add_argument('--top_k', default=50, type=int, help="top-k采样范围")
    parser.add_argument('--repetition_penalty', default=1.18, type=float, help="重复惩罚系数")
    parser.add_argument('--no_repeat_ngram_size', default=4, type=int, help="禁止重复n-gram大小")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="运行设备")
    return parser.parse_args()


if __name__ == "__main__":
    app = MyGPTDesktopApp(parse_args())
    app.mainloop()
