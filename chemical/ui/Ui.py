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

async def run_browser_task_sync(
        task: str,
) -> str:
    try:
        print('task', task)
        agent = Agent(
            task=task,
            extend_system_message=extend_system_message,
            llm=llm
        )
        result = await agent.run()
        print('最终结果:', str(result.final_result()))
        return str(result.final_result())
    except Exception as e:
        return f'Error: {str(e)}'

def create_ui():
    with gr.Blocks(title='Browser Use GUI') as interface:
        gr.Markdown('# Browser Use Task Automation')

        with gr.Row():
            with gr.Column():
                task = gr.Textbox(
                    label='任务描述',
                    placeholder='Task 描述',
                    lines=3,
                )
                submit_btn = gr.Button('运行任务')

            with gr.Column():
                output = gr.Textbox(label='输出结果', lines=10, interactive=False)

        submit_btn.click(
            fn=run_browser_task_sync,
            inputs=[task],
            outputs=[output],
        )

    return interface