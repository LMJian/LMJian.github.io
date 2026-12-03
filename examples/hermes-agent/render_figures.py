"""Render the Hermes teaching diagrams with Pillow and a supplied CJK font."""

import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--font', type=Path, required=True)
parser.add_argument('--contact-sheet', type=Path)
args = parser.parse_args()
ROOT = args.output
ROOT.mkdir(parents=True, exist_ok=True)
FONT = str(args.font)
BG, INK, MUTED = '#f4f7fc', '#172b4d', '#53657d'
BLUE, TEAL, ORANGE, PURPLE = '#dceaff', '#d5f3ed', '#fff0d6', '#ece3ff'


def font(size):
    return ImageFont.truetype(FONT, size)


def canvas(title, subtitle):
    im = Image.new('RGB', (1200, 720), BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((36, 30, 44, 104), 4, fill='#397bea')
    d.text((64, 30), title, font=font(36), fill=INK)
    d.text((64, 83), subtitle, font=font(21), fill=MUTED)
    return im, d


def fitted_font(text, size, width):
    while size > 18 and font(size).getlength(text) > width:
        size -= 1
    result = font(size)
    if result.getlength(text) > width:
        raise ValueError(f'Label exceeds box width: {text}')
    return result


def box(d, xy, title, lines=(), fill=BLUE, size=25):
    x0,y0,x1,y1=xy
    d.rounded_rectangle(xy, 18, fill=fill, outline='#b8c8dd', width=2)
    text_y=y0+18
    d.text(((x0+x1)/2,text_y),title,font=fitted_font(title, size, x1-x0-24),fill=INK,anchor='mt')
    for i,line in enumerate(lines):
        d.text(((x0+x1)/2,text_y+45+i*32),line,font=fitted_font(line, 21, x1-x0-24),fill=MUTED,anchor='mt')


def arrow(d, pts, label=None, label_at=None):
    d.line(pts, fill='#637d9d', width=4, joint='curve')
    x,y=pts[-1]; px,py=pts[-2]; angle=math.atan2(y-py,x-px)
    wing=12
    triangle=[(x,y),(x-wing*math.cos(angle-.5),y-wing*math.sin(angle-.5)),(x-wing*math.cos(angle+.5),y-wing*math.sin(angle+.5))]
    d.polygon(triangle,fill='#637d9d')
    if label:
        d.text(label_at,label,font=font(20),fill=MUTED,anchor='mm')


def footer(d,text):
    d.text((60,671),text,font=font(20),fill=MUTED)

im,d=canvas('一次任务，是怎样被推进的','模型负责选择行动，运行时负责执行、记录与约束')
box(d,(65,185,305,330),'用户目标',('任务与验收条件',),TEAL)
box(d,(410,185,725,330),'模型决策',('回答 / 工具名 + 参数',),BLUE)
box(d,(835,185,1135,330),'最终输出',('产物路径与验证结果',),TEAL)
arrow(d,[(305,255),(410,255)])
arrow(d,[(725,255),(835,255)],'完成', (780,226))
box(d,(410,430,725,565),'工具执行',('校验参数 → 调用工具', '文件 / 命令 / 外部服务'),ORANGE)
arrow(d,[(565,330),(565,430)],'继续行动',(650,380))
arrow(d,[(410,497),(350,497),(350,350),(445,350),(445,330)])
d.text((90,470),'工具结果回填',font=font(23),fill=INK)
box(d,(835,430,1135,565),'上下文与状态',('指令、历史、技能、记忆', '会话数据库与运行记录'),PURPLE)
arrow(d,[(900,430),(900,385),(725,385),(725,330)])
footer(d,'结束条件包括完成、预算耗尽、用户中断或阻塞。工具执行环境决定实际访问范围。')
im.save(ROOT/'01-agent-loop.png')

im,d=canvas('哪些信息，应该保存在哪里','用信息的用途选择存储位置，减少遗忘与重复输入')
items=[((60,165,585,300),'当前上下文',('本轮目标、最近消息、工具结果', '容量受模型窗口限制，可压缩'),BLUE),((615,165,1140,300),'会话档案 · SQLite',('保存过去的对话与工具交互', '按关键词搜索，再展开命中附近'),TEAL),((60,325,585,460),'持久记忆 · MEMORY / USER',('跨任务的关键事实与偏好', '会话开始时加载快照'),PURPLE),((615,325,1140,460),'项目上下文 · AGENTS.md',('架构、测试命令、项目规范', '启动与访问子目录时发现'),BLUE),((60,485,585,620),'技能 · SKILL.md',('可复用的方法、步骤与验收', '按需读取脚本、模板和参考资料'),ORANGE),((615,485,1140,620),'任务看板 · Kanban',('依赖、状态、心跳、评论与结果', '支持跨运行交接和恢复'),TEAL)]
for xy,title,lines,color in items: box(d,xy,title,lines,color)
footer(d,'文件中的事实与规则也会过期，关键任务需要核对版本、时间和实际产物。')
im.save(ROOT/'02-state-and-memory.png')

im,d=canvas('五种扩展方式，各自负责什么','先判断缺少的能力，再选择对应的扩展入口')
box(d,(60,165,355,315),'Skill · 做事方法',('何时使用', '步骤、模板、验收'),PURPLE)
box(d,(450,165,750,315),'模型与运行时',('理解目标、选择工具', '执行并回填结果'),BLUE)
box(d,(845,165,1140,315),'Tool · 可执行能力',('参数与返回值', '读取、查询、计算'),TEAL)
arrow(d,[(355,240),(450,240)])
arrow(d,[(750,240),(845,240)])
box(d,(845,410,1140,550),'MCP · 服务接入',('stdio / HTTP', '外部工具与数据服务'),TEAL)
arrow(d,[(990,315),(990,410)])
box(d,(450,410,750,550),'Hook · 生命周期',('调用前校验', '调用后指标、结果处理'),ORANGE)
arrow(d,[(600,410),(600,360),(800,360),(800,280)])
box(d,(60,410,355,550),'Plugin · 扩展分发',('工具、Hook、命令', 'Provider 与平台适配'),PURPLE)
arrow(d,[(355,480),(450,480)])
footer(d,'工具和服务仍须校验权限，技能中的文字指令需要执行层能力才能落地。')
im.save(ROOT/'03-extension-layers.png')

im,d=canvas('定时任务从创建到投递','一次触发通常对应一次独立会话，保存输出后再投递')
box(d,(60,170,345,310),'调度定义',('时间 / 时区 / 技能', 'prompt 或脚本'),BLUE)
box(d,(455,170,745,310),'Gateway 调度器',('检查到期任务', '启动本轮执行'),PURPLE)
box(d,(855,170,1140,310),'本轮任务',('新 Agent 会话', '或 --no-agent 脚本'),TEAL)
arrow(d,[(345,240),(455,240)])
arrow(d,[(745,240),(855,240)])
box(d,(855,420,1140,555),'保存本地输出',('时间、结果与错误', 'cron/output/<job_id>'),BLUE)
arrow(d,[(995,310),(995,420)])
box(d,(455,420,745,555),'结果投递',('local / origin / 平台', '执行与送达分别验证'),TEAL)
arrow(d,[(855,488),(745,488)])
box(d,(60,420,345,555),'下游任务',('context_from', '读取最近完成的输出'),ORANGE)
arrow(d,[(855,555),(855,605),(202,605),(202,555)])
footer(d,'context_from 传递历史输出。要求同一批次严格顺序完成时，需要显式依赖或串行执行。')
im.save(ROOT/'04-cron-flow.png')

im,d=canvas('Kanban 如何调度多个 Profile','数据库保存协作状态，Worker 通过看板与文件交接')
box(d,(60,180,325,330),'控制入口',('CLI / Gateway', 'Dashboard / 用户反馈'),PURPLE)
box(d,(445,180,755,330),'Board · SQLite',('任务、依赖、评论', '认领、心跳、事件'),BLUE)
box(d,(870,180,1140,330),'Dispatcher',('推进 ready', '原子认领并启动'),ORANGE)
arrow(d,[(325,255),(445,255)])
arrow(d,[(755,255),(870,255)])
for x,title,sub in [(60,'Worker · searcher','检索资料'),(450,'Worker · writer','章节写作'),(840,'Worker · reviewer','检查引用')]:
    box(d,(x,455,x+300,580),title,(sub,'指定 Profile + Workspace'),TEAL,23)
arrow(d,[(1000,330),(1000,395),(210,395),(210,455)])
arrow(d,[(600,395),(600,455)])
arrow(d,[(990,395),(990,455)])
arrow(d,[(600,580),(600,625),(385,625),(385,330),(445,330)])
d.text((670,607),'产物、评论、完成或阻塞',font=font(21),fill=MUTED)
footer(d,'任务认领控制调度竞争，业务幂等处理重复执行。Tenant 用于标识业务上下文。')
im.save(ROOT/'05-kanban-runtime.png')

im,d=canvas('研究报告的任务依赖图','先确认方案，各章节独立推进，全部通过后汇合')
box(d,(60,155,360,245),'确认研究方案',('负责人 + 用户',),PURPLE,24)
box(d,(60,290,360,380),'创建完整任务图',('目标、契约、依赖、技能',),BLUE,24)
arrow(d,[(210,245),(210,290)])
# Two chapter rows across the top right.
for y,n in [(155,'1'),(305,'2')]:
    box(d,(435,y,645,y+100),'检索 · 章节 '+n,('research.json',),TEAL,23)
    box(d,(695,y,905,y+100),'写作 · 章节 '+n,('section.json',),BLUE,23)
    box(d,(955,y,1160,y+100),'章节校验',('validation.json',),ORANGE,23)
    arrow(d,[(645,y+50),(695,y+50)])
    arrow(d,[(905,y+50),(955,y+50)])
arrow(d,[(360,335),(395,335),(395,205),(435,205)])
arrow(d,[(395,335),(395,355),(435,355)])
box(d,(60,505,250,615),'负责人交付',('路径、版本、风险',),TEAL,23)
box(d,(310,505,530,615),'报告渲染',('HTML + 版本索引',),TEAL,23)
box(d,(590,505,810,615),'结果校验',('全局引用与完整性',),ORANGE,23)
box(d,(870,505,1140,615),'跨章节综合',('research_result.json',),PURPLE,23)
arrow(d,[(1058,255),(1180,255),(1180,460),(1005,460),(1005,505)])
arrow(d,[(1058,405),(1058,460)])
arrow(d,[(870,560),(810,560)])
arrow(d,[(590,560),(530,560)])
arrow(d,[(310,560),(250,560)])
footer(d,'各章节通过后汇合。最终校验通过、报告和版本索引就绪后，负责人完成交付。')
im.save(ROOT/'06-research-dag.png')

im,d=canvas('上下文压缩，保留了哪些信息','压缩的是本轮输入中的历史内容，会话档案仍用于回查')
box(d,(60,160,360,310),'必要头部',('系统规则与开场目标',),BLUE)
box(d,(410,160,770,310),'较早历史',('大量旧工具输出', '中间讨论与进展'),ORANGE)
box(d,(820,160,1140,310),'近期尾部',('最近消息', '工具调用 + 工具结果'),TEAL)
arrow(d,[(210,310),(210,440)])
arrow(d,[(590,310),(590,360)],'清理与摘要',(690,340))
box(d,(410,360,770,420),'辅助摘要模型',(),PURPLE,24)
arrow(d,[(590,420),(590,455)])
arrow(d,[(980,310),(980,440)])
box(d,(60,455,360,600),'保留头部',('稳定的任务与规则',),BLUE)
box(d,(410,455,770,600),'结构化摘要',('目标、约束、决策、进展', '文件位置与后续操作'),PURPLE)
box(d,(820,455,1140,600),'保留近期消息',('按预算与保护条数保留', '边界保持工具消息配对'),TEAL)
footer(d,'再次压缩时更新已有摘要。最终输入由头部、摘要和尾部共同组成，摘要存在信息损失。')
im.save(ROOT/'07-context-compression.png')

im,d=canvas('Profile 的状态目录与访问范围','配置和记忆按 Profile 组织，文件与外部账号另行授权')
box(d,(60,160,560,360),'Profile · coder',('HERMES_HOME → profiles/coder', 'config / state.db / memories / skills'),BLUE)
box(d,(640,160,1140,360),'Profile · researcher',('HERMES_HOME → profiles/researcher', 'config / state.db / memories / skills'),PURPLE)
box(d,(60,465,560,605),'项目文件与 Workspace',('指定目录、容器挂载与文件权限', '多个 Profile 可能访问同一个项目'),TEAL)
box(d,(640,465,1140,605),'外部服务与认证',('API Key、OAuth、服务端对象权限', '创建或克隆时检查凭证继承范围'),ORANGE)
arrow(d,[(310,360),(310,465)])
arrow(d,[(890,360),(890,465)])
arrow(d,[(560,300),(600,300),(600,425),(890,425),(890,465)])
arrow(d,[(640,300),(610,300),(610,405),(310,405),(310,465)])
footer(d,'Profile 保存应用状态。操作系统账户、执行环境与服务端授权共同决定实际访问能力。')
im.save(ROOT/'08-profile-boundaries.png')

im,d=canvas('一个研究结论，怎样追溯到来源','向右表示证据支撑，文件通过 ID 保存反向引用')
box(d,(60,180,300,355),'可引用来源',('src-s001-001', 'URL / 文档编号 / 定位'),TEAL,24)
box(d,(340,180,580,355),'可复核事实',('fact-s001-001', 'text + source_ids'),BLUE,24)
box(d,(620,180,860,355),'证据链',('ev-s001-001', 'fact_ids + source_ids'),PURPLE,24)
box(d,(900,180,1140,355),'章节关键发现',('finding-s001-001', 'evidence_chain_ids'),ORANGE,24)
arrow(d,[(300,267),(340,267)])
arrow(d,[(580,267),(620,267)])
arrow(d,[(860,267),(900,267)])
box(d,(60,455,570,600),'程序检查引用结构',('集合非空、编号唯一、引用存在', '证据链保留事实来源'),BLUE)
box(d,(630,455,1140,600),'Reviewer 复核证据含义',('原文是否支持判断、版本是否一致', '事实、推断与未知项分别记录'),TEAL)
footer(d,'同一证据链可以支持多个判断，多个来源也可以支持同一事实。结构通过后仍需复核原文。')
im.save(ROOT/'09-evidence-lineage.png')

im,d=canvas('校验不通过后，任务怎样继续','校验文件记录内容结果，看板记录执行状态')
box(d,(60,170,345,310),'章节校验未通过',('validation = failed / blocked', '保存问题与影响范围'),ORANGE,24)
box(d,(455,170,745,310),'任务进入 blocked',('评论保存统一反馈', '暂停受影响的下游'),PURPLE,24)
box(d,(855,170,1140,310),'负责人处理',('补输入、确认口径', '判断是否需要上游返工'),BLUE,24)
arrow(d,[(345,240),(455,240)])
arrow(d,[(745,240),(855,240)])
box(d,(680,430,1140,575),'补充后继续原任务',('约束与评论补齐 → unblock', '原角色读取交接并重新执行'),TEAL,24)
arrow(d,[(920,310),(920,430)])
box(d,(60,430,600,575),'上游返工后重新校验',('创建最小返工，关联 retry_of_task_id', '更新依赖，保留未受影响章节'),ORANGE,24)
arrow(d,[(1070,310),(1170,310),(1170,385),(330,385),(330,430)])
footer(d,'两条恢复路径都需重新核验。校验通过且任务完成后，下游才读取新的有效产物。')
im.save(ROOT/'10-research-rework.png')

if args.contact_sheet:
    files = sorted(ROOT.glob('*.png'))
    rows = math.ceil(len(files) / 2)
    thumbs = Image.new('RGB', (1200, rows * 360), 'white')
    for i, path in enumerate(files):
        pic = Image.open(path).resize((600, 360))
        thumbs.paste(pic, ((i % 2) * 600, (i // 2) * 360))
    thumbs.save(args.contact_sheet)
print('Rendered 10 figures')
