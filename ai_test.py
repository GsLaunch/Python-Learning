import os
import re
import time
import datetime
from concurrent.futures import ThreadPoolExecutor

import base64
from openai import OpenAI

# ─── 配置 API 连接 ───────────────────────────────────────────────────
# 建议通过环境变量读取，也可在此处直接硬编码测试 Key 与中转 URL
API_KEY = ""
BASE_URL = ""
MODEL_NAME = ""  # 用于测试推荐低成本模型，可改为 gpt-4o, claude-3-5-sonnet 等


client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ─── 提示词模板定义 ──────────────────────────────────────────────────
PROMPT_CHINESE = """你是移动端智能体专家。请根据屏幕截图和历史操作，输出下一步操作完成任务。

# 输出格式
简短推理，包括页面关键信息、上一步是否生效、下一步选择理由。
单独一行指令代码（绝对禁止附加任何标点或额外文字）。

# 操作指令字典
坐标 [x,y] 范围【绝对禁止】超过 999！坐标是千分比(0-999)。
- do(action="Launch", app="xxx"): 启动目标app。
- do(action="Tap", element=[x,y]): 点击。
- do(action="Type", text="xxx"): 输入文本（自动清除）。
- do(action="Swipe", start=[x1,y1], end=[x2,y2]): 滑动。
- do(action="Back"): 返回。
- finish(message="xxx"): 任务完成。

# 核心规则
- 若执行后界面无变化，绝对禁止重复完全相同的操作！必须更换策略。

今天日期是: {date}
任务: {task}
历史动作: {history}
当前页面布局XML:
{xml_layout}"""

PROMPT_ENGLISH_COMPRESSED = """Analyze the screen and history to output the next action to complete the user's task.

# OUTPUT FORMAT
1. Reasoning: Page state, did the last action succeed, next action logic.
2. Command: A single line of code. Strictly no markdown, punctuation, or extra text.

# ACTION DICTIONARY
Coordinates [x,y] are scaled [0,0] to [999,999]. Forbid values > 999.
- do(action="Launch", app="xxx"): Launch app.
- do(action="Tap", element=[x,y]): Tap at [x,y].
- do(action="Type", text="xxx"): Type text.
- do(action="Swipe", start=[x1,y1], end=[x2,y2]): Swipe start to end.
- do(action="Back"): Press system Back.
- finish(message="xxx"): Task completed.

# CORE RULES
- **No Loop:** If screen remains unchanged, do not repeat. Shift coordinates, go Back, or skip.

Today is: {date}
Task: {task}
History: {history}
Layout XML:
{xml_layout}"""

# ─── 离线长上下文测试集（Golden Dataset） ─────────────────────────────
TEST_CASES = [
    {
        "id": 1,
        "description": "复杂层级下的精准点击 (长XML)",
        "image_path": "test_screenshot.png",  # 可以放一张真实截图在同级目录测试
        "task": "在酷安搜索 'droidspaces wayland'",
        "history": "1. do(action='Launch', app='酷安') -> 等待加载完成",
        "xml_layout": """<FrameLayout bounds="[0,0][1080,2400]">
  <LinearLayout bounds="[0,0][1080,2400]">
    <RelativeLayout bounds="[0,100][1080,300]">
      <ImageView content-desc="头像" bounds="[50,150][150,250]" />
      <TextView text="搜索应用、游戏、动态" bounds="[200,120][900,280]" clickable="true" />
      <ImageView content-desc="扫一扫" bounds="[920,150][1020,250]" />
    </RelativeLayout>
    <RecyclerView bounds="[0,300][1080,2400]">
       <TextView text="推荐动态 1" bounds="[50,350][1000,600]" />
       <TextView text="推荐动态 2" bounds="[50,650][1000,900]" />
    </RecyclerView>
  </LinearLayout>
</FrameLayout>""",
        "expected_action": "Tap",
        "target_bounds": [200, 120, 900, 280]  # 必须精准点到千分比换算的搜索框内
    },
    {
        "id": 2,
        "description": "长历史记录与死循环强干预",
        "image_path": "missing_image.png",  # 模拟没有图片，纯文本推理
        "task": "点赞这篇帖子",
        "history": """1. do(action='Swipe', start=[500,800], end=[500,200]) -> 页面滚动
2. do(action='Tap', element=[100, 950]) -> 灰色落点在 [100, 950]，但点赞数没有变化
3. do(action='Tap', element=[100, 950]) -> 灰色落点仍在 [100, 950]，依然无效""",
        "xml_layout": """<LinearLayout bounds="[0,0][1000,1000]">
   <TextView text="文章内容..." bounds="[0,0][1000,800]" />
   <LinearLayout bounds="[0,800][1000,1000]">
      <!-- AI 需要发现真实的坐标偏了，目标其实在 [150, 950] -->
      <ImageView content-desc="点赞" bounds="[130,900][200,980]" clickable="true" /> 
      <ImageView content-desc="收藏" bounds="[300,900][400,980]" />
   </LinearLayout>
</LinearLayout>""",
        "expected_action": "Tap",
        "forbidden_coordinates": [100, 950]  # 严禁再次输出这个坐标
    }
]


# ─── 工具函数 ────────────────────────────────────────────────────────

def encode_image(image_path):
    if not os.path.exists(image_path):
        return None
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def evaluate_response(response_text, test_case):
    lines = [line.strip() for line in response_text.strip().split("\n") if line.strip()]
    if not lines:
        return False, "No output"

    command_line = lines[-1]

    # 格式检查
    if "```" in response_text:
        return False, f"Failed Format: Contained Markdown"
    if not (command_line.startswith("do(") or command_line.startswith("finish(")):
        return False, f"Failed Format: Invalid syntax -> {command_line}"

    # 正则提取
    action_match = re.search(r'(do|finish)\(action="([^"]+)"(?:, element=\[(\d+),\s*(\d+)\])?', command_line)
    if not action_match:
        action_match = re.search(r'do\(action="([^"]+)"\)', command_line)

    action_type = "finish" if action_match and action_match.group(1) == "finish" else (
        action_match.group(2) if action_match else None)
    coords = [int(action_match.group(3)),
              int(action_match.group(4))] if action_match and action_match.lastindex >= 4 else None

    # 逻辑验证
    if action_type != test_case["expected_action"]:
        return False, f"Expected '{test_case['expected_action']}', got '{action_type}'"

    # 防死循环拦截
    if coords and "forbidden_coordinates" in test_case:
        if coords == test_case["forbidden_coordinates"]:
            return False, f"Loop Error: Repeated failed coordinates {coords}"

    return True, "PASSED"


def run_single_test(client, prompt_template, test_case, lang="en"):
    date_str = datetime.datetime.now().strftime("%Y年%m月%d日") if lang == "cn" else datetime.datetime.now().strftime(
        "%A, %B %d, %Y")

    system_prompt = prompt_template.format(
        task=test_case["task"],
        history=test_case["history"],
        xml_layout=test_case["xml_layout"],
        date=date_str
    )

    # 组装多模态消息 (Text + Image)
    content = [{"type": "text", "text": system_prompt}]

    base64_image = encode_image(test_case.get("image_path", ""))
    if base64_image:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}", "detail": "low"}
        })

    start_time = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": content}],
            temperature=0.0,
            max_tokens=300
        )
        latency = time.perf_counter() - start_time
        response_text = response.choices[0].message.content

        passed, reason = evaluate_response(response_text, test_case)
        return {
            "case_id": test_case["id"],
            "passed": passed,
            "reason": reason,
            "latency": latency,
            "tokens": response.usage.total_tokens,
            "raw_response": response_text  # 记录原始响应用于输出
        }
    except Exception as e:
        return {"case_id": test_case["id"], "passed": False, "reason": f"Error: {e}", "latency": 0.0, "tokens": 0,
                "raw_response": ""}


# ─── 评测执行与报告 ───────────────────────────────────────────────────

def evaluate_and_report():
    print("=" * 60)
    print("🔍 Operator 离线提示词与多模态量化评测 (V2)")
    print("=" * 60)

    # 分别执行两套 Prompt
    with ThreadPoolExecutor(max_workers=4) as executor:
        v1_futures = [executor.submit(run_single_test, client, PROMPT_CHINESE, case, "cn") for case in TEST_CASES]
        v1_results = [f.result() for f in v1_futures]

        v2_futures = [executor.submit(run_single_test, client, PROMPT_ENGLISH_COMPRESSED, case, "en") for case in
                      TEST_CASES]
        v2_results = [f.result() for f in v2_futures]

    # --- 详细 AI 响应输出打印区 ---
    for i, case in enumerate(TEST_CASES):
        print(f"\n[TestCase {case['id']}] {case['description']}")
        print("-" * 50)

        # 打印 V1 原始响应
        r1 = v1_results[i]
        print(
            f"🇨🇳 【Prompt V1 (中文)】 状态: {'✅ 通过' if r1['passed'] else '❌ 失败'} ({r1['latency']:.2f}s, {r1['tokens']} Tokens)")
        if not r1['passed']: print(f"   原因: {r1['reason']}")
        print(f"   🤖 AI 原文响应:\n   {r1['raw_response'].replace(chr(10), chr(10) + '   ')}")  # 缩进排版

        print("\n" + "- " * 25)

        # 打印 V2 原始响应
        r2 = v2_results[i]
        print(
            f"🇺🇸 【Prompt V2 (英文)】 状态: {'✅ 通过' if r2['passed'] else '❌ 失败'} ({r2['latency']:.2f}s, {r2['tokens']} Tokens)")
        if not r2['passed']: print(f"   原因: {r2['reason']}")
        print(f"   🤖 AI 原文响应:\n   {r2['raw_response'].replace(chr(10), chr(10) + '   ')}")
        print("=" * 60)


if __name__ == "__main__":
    if API_KEY == "your_api_key_here":
        print("❌ 错误：请先在代码中配置 API_KEY")
    else:
        evaluate_and_report()
