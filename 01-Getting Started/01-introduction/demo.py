# 导入gradio
import gradio as gr
# 导入transformers相关包
from transformers import pipeline
# 通过Interface加载pipeline并启动文本分类服务
# 注意："question-answering"（阅读理解）Pipeline 已在 Transformers v5 中移除，
# 因此这里改用 v4 / v5 均支持的 "text-classification"（文本分类）任务
# 如果无法通过这种方式加载，可以采用离线加载的方式
gr.Interface.from_pipeline(pipeline("text-classification", model="uer/roberta-base-finetuned-dianping-chinese")).launch()
