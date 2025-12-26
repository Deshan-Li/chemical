import gradio as gr
import os
from browser_use import Agent
from browser_use.llm import ChatOpenRouter
from dotenv import load_dotenv

load_dotenv()
apikey = os.getenv("router_api_key")
model = os.getenv("router_model")
url = os.getenv("router_url")

llm = ChatOpenRouter(api_key=apikey, model=model, base_url=url)

extend_system_message = """
1.请始终使用中文进行回答
2.在碰到你无法确定的事情或需要用户帮助时，请调用相关工具请求用户帮助
"""

# 全局变量用于存储当前任务的日志
current_logs = []

async def run_browser_task_sync(
        task: str,
        progress=gr.Progress()
) -> tuple[str, str]:
    """执行浏览器任务并实时输出进度"""
    global current_logs
    current_logs = []  # 重置日志

    try:
        print('task', task)

        # 实时步骤回调
        async def on_step(browser_state, model_output, step_num):
            """每一步执行后的回调"""
            step_log = f"\n{'='*60}\n"
            step_log += f"📍 Step {step_num}\n"
            step_log += f"{'='*60}\n"

            # 思考过程
            if model_output.current_state.thinking:
                step_log += f"\n💡 思考:\n{model_output.current_state.thinking}\n"

            # 上一步评估
            if model_output.current_state.evaluation_previous_goal:
                step_log += f"\n📊 评估: {model_output.current_state.evaluation_previous_goal}\n"

            # 记忆
            if model_output.current_state.memory:
                step_log += f"\n🧠 记忆: {model_output.current_state.memory}\n"

            # 下一步目标
            if model_output.current_state.next_goal:
                step_log += f"\n🎯 目标: {model_output.current_state.next_goal}\n"

            # 当前页面
            step_log += f"\n🌐 页面: {browser_state.url}\n"

            # 动作列表
            if model_output.action:
                step_log += f"\n▶️  动作:\n"
                for i, action in enumerate(model_output.action, 1):
                    action_data = action.model_dump(exclude_unset=True)
                    action_name = next(iter(action_data.keys())) if action_data else 'unknown'
                    params = action_data.get(action_name, {})
                    step_log += f"  {i}. {action_name}: {params}\n"

            current_logs.append(step_log)

            # 使用 progress 更新进度
            progress(step_num / 100, desc=f"Step {step_num}")

        # 完成回调
        async def on_done(history):
            """任务完成后的回调"""
            final_log = f"\n{'='*60}\n"
            final_log += "✅ 任务完成!\n"
            final_log += f"{'='*60}\n"
            current_logs.append(final_log)

        agent = Agent(
            task=task,
            extend_system_message=extend_system_message,
            llm=llm,
            register_new_step_callback=on_step,
            register_done_callback=on_done
        )

        # 初始化日志
        init_log = f"🚀 开始执行任务: {task}\n"
        current_logs.append(init_log)

        result = await agent.run()

        print('最终结果:', str(result.final_result()))
        final_result = str(result.final_result())

        # 返回完整日志和最终结果
        return "\n".join(current_logs), final_result

    except Exception as e:
        error_log = f"\n❌ 错误: {str(e)}\n"
        current_logs.append(error_log)
        return "\n".join(current_logs), f'Error: {str(e)}'


def create_ui():
    # Gradio 6.0 兼容：theme 参数移到 launch() 方法
    with gr.Blocks(title='Browser Use GUI') as interface:
        gr.Markdown('# 🤖 Browser Use Task Automation')
        gr.Markdown('实时查看浏览器自动化任务的执行过程')

        with gr.Row():
            # 左侧：输入区域
            with gr.Column(scale=1):
                task = gr.Textbox(
                    label='📝 任务描述',
                    placeholder='请输入要执行的任务，例如：搜索Python教程并总结前3个结果',
                    lines=5,
                )
                submit_btn = gr.Button('▶️  运行任务', variant='primary')

                gr.Markdown('---')
                gr.Markdown('### 📌 提示')
                gr.Markdown('''
                - Agent 会自动执行浏览器操作
                - 实时日志会显示每一步的思考和动作
                - 任务完成后会在右下方显示最终结果
                ''')

            # 右侧：输出区域
            with gr.Column(scale=2):
                # 实时日志窗口
                log_output = gr.Textbox(
                    label='📊 实时执行日志',
                    lines=20,
                    interactive=False
                )

                # 最终结果窗口
                result_output = gr.Textbox(
                    label='✅ 最终结果',
                    lines=8,
                    interactive=False
                )

        # 绑定事件
        submit_btn.click(
            fn=run_browser_task_sync,
            inputs=[task],
            outputs=[log_output, result_output],
        )

    return interface