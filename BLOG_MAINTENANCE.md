# Technical Notes 博客维护与发布手册

本文档说明当前 Hugo 博客的目录结构、日常维护方式、新文章发布流程、样式修改位置，以及如何将博客发布到公网。

## 1. 项目位置与技术栈

- 项目目录：`/Users/mingmingha/Desktop/UniMixerV2/research-blog`
- 静态站点生成器：Hugo
- 本机 Hugo：`/opt/homebrew/bin/hugo`
- 配置文件：`hugo.yaml`
- 内容格式：Markdown
- 本地预览地址：`http://localhost:1313/`

Hugo 会读取配置、Markdown 内容、模板和样式，生成可以直接部署的静态 HTML 网站。

## 2. 目录结构

```text
research-blog/
├── assets/
│   ├── css/main.css              # 全站样式
│   └── js/main.js                # 导航、深浅主题等交互
├── content/
│   ├── _index.md                 # 首页内容配置
│   ├── about.md                  # 关于页面
│   └── posts/
│       ├── _index.md             # 文章归档页配置
│       └── article-name/
│           └── index.md          # 单篇文章
├── layouts/
│   ├── index.html                # 首页模板
│   ├── 404.html                  # 404 页面
│   ├── _default/
│   │   ├── baseof.html           # HTML 基础骨架
│   │   ├── list.html             # 归档和标签列表
│   │   └── single.html           # 文章详情页
│   └── partials/
│       ├── header.html            # 内页顶部导航
│       └── footer.html            # 页脚
├── static/
│   ├── images/                   # 图片资源
│   └── files/                    # PDF 等下载文件
├── public/                       # Hugo 自动生成的站点
├── hugo.yaml                     # 网站配置
└── BLOG_MAINTENANCE.md           # 本维护手册
```

### 重要原则

不要直接编辑 `public/` 中的文件。该目录是构建产物，每次执行 Hugo 构建都可能被覆盖。

需要修改网站时，只编辑以下源文件：

- 文章：`content/`
- 图片和附件：`static/`
- 页面结构：`layouts/`
- 样式：`assets/css/main.css`
- 交互：`assets/js/main.js`
- 网站配置：`hugo.yaml`

## 3. 本地启动与预览

进入博客目录：

```bash
cd /Users/mingmingha/Desktop/UniMixerV2/research-blog
```

启动本地预览：

```bash
hugo server --bind 127.0.0.1 --port 1313 --disableFastRender
```

然后访问：

```text
http://localhost:1313/
```

Hugo 会监听源文件变化。保存 Markdown、HTML 或 CSS 后，浏览器通常会自动刷新。

停止预览服务：在启动服务的终端中按 `Control + C`。

### 常见问题

如果出现 `localhost 拒绝建立连接`，说明预览服务没有启动，重新运行 `hugo server` 即可。

不要直接用浏览器打开 `layouts/*.html`。这些文件包含 Hugo 模板语法，例如 `{{ .Title }}`，必须由 Hugo 解析后才能显示。

如果端口 1313 已被占用，可以使用其他端口：

```bash
hugo server --bind 127.0.0.1 --port 1314
```

对应访问 `http://localhost:1314/`。

## 4. 新建文章

推荐每篇文章使用独立目录，便于后续存放该文章专属图片：

```text
content/posts/article-slug/index.md
```

其中 `article-slug` 使用简短英文、小写字母和连字符，例如：

```text
content/posts/scaling-roi-search/index.md
```

### 文章模板

```markdown
---
title: "文章标题"
description: "用于搜索引擎和页面元信息的简短描述。"
date: 2026-12-01
weight: 1
tags: ["UniMixer", "Scaling ROI", "推荐系统"]
categories: ["Model Scaling"]
summary: "显示在首页和文章列表中的一句话摘要。"
draft: true
---

## 问题背景

正文内容。

## 方法

正文内容。

## 实验结果

正文内容。

## 结论

正文内容。
```

字段说明：

| 字段 | 是否建议填写 | 用途 |
|---|---|---|
| `title` | 必填 | 文章标题 |
| `description` | 必填 | SEO 描述和页面简介 |
| `date` | 必填 | 发布时间，建议使用 `YYYY-MM-DD` |
| `weight` | 可选 | 相同日期下的排序 |
| `tags` | 建议 | 主题标签，可填写多个 |
| `categories` | 建议 | 内容大类 |
| `summary` | 必填 | 首页文章摘要 |
| `draft` | 建议 | `true` 表示草稿，正式发布前改为 `false` 或删除 |

预览草稿文章：

```bash
hugo server -D --bind 127.0.0.1 --port 1313
```

正式构建默认不会包含 `draft: true` 的文章。

## 5. Markdown 写作说明

### 标题层级

文章标题由 Front Matter 中的 `title` 生成，正文从二级标题开始：

```markdown
## 一级章节

### 二级章节
```

不建议在正文中再次使用 `# 文章标题`。

### 图片

全站共享图片放在：

```text
static/images/
```

Markdown 中使用：

```markdown
![模型结构图](/images/model-structure.png)
```

文件名建议使用英文、小写和连字符，不使用空格。

### PDF 和附件

PDF 放在：

```text
static/files/
```

文章中链接：

```markdown
[下载论文 PDF](/files/paper.pdf)
```

### 数学公式

当前博客已经加载 MathJax。

行内公式：

```markdown
$y = Wx + b$
```

独立公式：

```markdown
$$
\operatorname{ROI}(M_i)=\frac{\Delta Q_i}{\Delta C_i}
$$
```

### 代码块

````markdown
```python
def compute_roi(delta_auc, delta_flops):
    return delta_auc / delta_flops
```
````

### 表格

```markdown
| 模型 | AUC | FLOPs |
|---|---:|---:|
| Base | 0.741 | 153.65M |
| UniMixer | 0.743 | 131.30M |
```

## 6. 修改网站信息

编辑 `hugo.yaml`：

```yaml
title: "Technical Notes"

params:
  description: "推荐系统、模型结构与 Scaling ROI 的研究笔记"
  author: "Mingming"
```

导航菜单也在 `hugo.yaml` 的 `menus.main` 中维护：

```yaml
menus:
  main:
    - name: "研究文章"
      pageRef: "/posts"
      weight: 10
```

`weight` 越小，菜单位置越靠前。

## 7. 当前首页设计的维护位置

当前首页参考 The Pragmatic Engineer 的信息结构：

- 居中的博客刊头
- 文字导航
- 左侧作者/站点信息
- 右侧按时间排列的文章流
- 标题使用无衬线字体，摘要使用衬线字体
- 当前固定使用方案 D 的钴蓝配色

主要文件：

- 首页结构：`layouts/index.html`
- 首页与全站样式：`assets/css/main.css`
- 页面基础结构：`layouts/_default/baseof.html`

方案 D 的主要 CSS 变量位于 `assets/css/main.css` 中的：

```css
[data-palette="d"] {
  --journal-page-bg: #f7f9fb;
  --journal-mast-bg: #eaf0f7;
  --journal-heading: #315a8c;
  --journal-copy: #48566a;
  --journal-soft: #8190a4;
  --journal-divider: #d5dee9;
  --journal-hover: #d46a4c;
}
```

调整字体大小时，重点搜索以下选择器：

```css
.journal-masthead h1
.journal-masthead nav a
.journal-entry h2
.journal-entry p
.journal-entry time
```

修改后需要同时检查桌面端和手机端的媒体查询样式。

## 8. 关于页面

关于页面位于：

```text
content/about.md
```

建议包含：

- 作者简介
- 主要研究方向
- 博客内容范围
- 联系方式
- 论文、GitHub 或其他主页链接

不要在公开仓库中写入私人手机号、内部系统地址、密钥或未公开业务数据。

## 9. 正式构建

发布前执行：

```bash
cd /Users/mingmingha/Desktop/UniMixerV2/research-blog
hugo --minify --cleanDestinationDir
```

生成结果位于：

```text
public/
```

`--cleanDestinationDir` 会清理旧的哈希 CSS 和 JavaScript 文件，避免 `public/` 长期累积无用构建产物。

构建成功后应看到 `Pages`、`Static files` 等统计信息，且命令没有报错。

## 10. 发布前检查清单

每次发布前至少检查以下项目：

1. `draft` 已删除或设置为 `false`。
2. 标题、摘要和发布日期正确。
3. 首页能够看到新文章。
4. 文章内图片和 PDF 链接可以打开。
5. 数学公式与代码块正常显示。
6. 桌面端和手机端没有文字重叠或横向滚动。
7. 导航、标签和关于页面可以访问。
8. `baseURL` 已设置为正式网站地址。
9. 没有发布内部数据、账号、密钥或隐私信息。
10. `hugo --minify --cleanDestinationDir` 构建成功。

## 11. 发布到 GitHub Pages

GitHub Pages 可以让任何人通过公网访问博客，并且适合 Hugo 静态站点。

### 11.1 创建 GitHub 仓库

有两种方式：

#### 个人主页仓库

仓库名必须是：

```text
YOUR_GITHUB_NAME.github.io
```

正式地址：

```text
https://YOUR_GITHUB_NAME.github.io/
```

对应 `hugo.yaml`：

```yaml
baseURL: "https://YOUR_GITHUB_NAME.github.io/"
```

#### 普通项目仓库

例如仓库名为 `technical-notes`，正式地址通常是：

```text
https://YOUR_GITHUB_NAME.github.io/technical-notes/
```

对应配置：

```yaml
baseURL: "https://YOUR_GITHUB_NAME.github.io/technical-notes/"
```

`baseURL` 必须以 `/` 结尾。

### 11.2 建议的忽略文件

在博客根目录创建 `.gitignore`：

```gitignore
.DS_Store
.hugo_build.lock
public/
resources/_gen/
```

使用 GitHub Actions 自动构建时，不需要提交 `public/`。

### 11.3 GitHub Actions 自动部署

在项目中创建：

```text
.github/workflows/hugo.yaml
```

内容如下：

```yaml
name: Deploy Hugo site to Pages

on:
  push:
    branches: ["main"]
  workflow_dispatch:

permissions:
  contents: read
  pages: write
  id-token: write

concurrency:
  group: pages
  cancel-in-progress: false

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout
        uses: actions/checkout@v4

      - name: Setup Hugo
        uses: peaceiris/actions-hugo@v3
        with:
          hugo-version: "0.170.1"
          extended: true

      - name: Setup Pages
        id: pages
        uses: actions/configure-pages@v5

      - name: Build
        run: hugo --minify --baseURL "${{ steps.pages.outputs.base_url }}/"

      - name: Upload artifact
        uses: actions/upload-pages-artifact@v3
        with:
          path: ./public

  deploy:
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    runs-on: ubuntu-latest
    needs: build
    steps:
      - name: Deploy
        id: deployment
        uses: actions/deploy-pages@v4
```

在 GitHub 仓库中打开：

```text
Settings → Pages → Build and deployment → Source
```

选择：

```text
GitHub Actions
```

以后每次向 `main` 分支推送修改，GitHub 会自动构建并发布。

## 12. 首次发布流程

```bash
cd /Users/mingmingha/Desktop/UniMixerV2/research-blog

git init
git add .
git commit -m "Initial Technical Notes blog"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_NAME/YOUR_REPOSITORY.git
git push -u origin main
```

推送前必须先完成：

1. 在 GitHub 创建目标仓库。
2. 将 `YOUR_GITHUB_NAME` 和 `YOUR_REPOSITORY` 替换为真实值。
3. 设置正确的 `baseURL`。
4. 添加 GitHub Actions 工作流。
5. 确认仓库中没有敏感文件。

## 13. 日常发布新文章

后续发布一篇文章的标准流程：

```bash
cd /Users/mingmingha/Desktop/UniMixerV2/research-blog

# 1. 新建或修改文章
# 2. 本地预览
hugo server -D --bind 127.0.0.1 --port 1313

# 3. 完成后将 draft 改为 false
# 4. 构建检查
hugo --minify --cleanDestinationDir

# 5. 提交并推送
git add .
git commit -m "Publish: 文章标题"
git push
```

推送后，在 GitHub 仓库的 `Actions` 页面确认部署任务成功。通常几分钟内公网网站会更新。

## 14. 自定义域名

如果后续购买域名，例如 `notes.example.com`：

1. 在 GitHub Pages 设置中填写自定义域名。
2. 在域名服务商处添加 GitHub Pages 要求的 DNS 记录。
3. 将 `hugo.yaml` 修改为：

```yaml
baseURL: "https://notes.example.com/"
```

4. 开启 GitHub Pages 的 `Enforce HTTPS`。
5. 重新推送并检查站内链接、图片和 sitemap。

DNS 生效可能需要几分钟到 48 小时。

## 15. 回滚与备份

建议所有内容都通过 Git 管理。发布出现问题时可以查看历史：

```bash
git log --oneline
```

优先通过新增修复提交回滚问题，不要随意删除整个项目或使用破坏性的 Git 命令。

文章中的原始图片、实验图表和 PDF 应保留一份独立备份。公开网站不应作为唯一存储位置。

## 16. 维护建议

- 每篇文章只解决一个明确问题。
- `summary` 控制在一到两句话。
- 图片在发布前压缩，避免首页加载过慢。
- 图片宽度通常不必超过 1600–2000 像素。
- 定期检查失效链接。
- 变更页面结构后同时检查首页、归档页、标签页和文章页。
- 修改 CSS 后清理构建目录，避免旧哈希资源长期累积。
- Hugo 升级前先提交当前代码，并在本地完整构建一次。

## 17. 当前状态

当前博客已经具备：

- 首页文章列表
- 文章详情页
- 文章归档页
- 标签和分类
- 关于页面
- 数学公式
- 代码高亮
- 响应式布局
- 深浅主题
- RSS、sitemap 和 robots.txt

当前尚未在项目中配置公网仓库地址和正式域名。正式发布前，需要确定 GitHub 用户名、仓库名称或自定义域名，并据此修改 `baseURL`。
