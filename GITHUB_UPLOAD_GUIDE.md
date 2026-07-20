# 本地项目上传到 GitHub 仓库教程

> **适用环境**：Windows + Git Bash  
> **场景**：从零开始，将本地代码首次推送到 GitHub

---

## 目录

1. [前置准备](#1-前置准备)
2. [方式一：新建本地仓库推送到远程新仓库](#2-方式一新建本地仓库推送到远程新仓库)
3. [方式二：已有本地代码推送到已有远程仓库](#3-方式二已有本地代码推送到已有远程仓库)
4. [常见问题](#4-常见问题)
5. [附：GitHub Personal Access Token 配置](#5-附github-personal-access-token-配置)

---

## 1. 前置准备

### 1.1 安装 Git

```bash
# 检查是否已安装
git --version
# → git version 2.x.x
```

如果未安装，前往 [git-scm.com](https://git-scm.com/) 下载安装。

### 1.2 配置 Git 用户信息（首次使用必须做）

```bash
git config --global user.name "你的GitHub用户名"
git config --global user.email "你的GitHub邮箱"
```

### 1.3 GitHub 身份认证

有两种方式：

| 方式 | 推荐度 | 说明 |
|------|--------|------|
| **Personal Access Token (PAT)** | ⭐⭐⭐ | 推荐，需要配置一次，后续可缓存 |
| SSH Key | ⭐⭐ | 安全但需要额外生成配置 |

> **⚠️ 注意**：2021年8月起 GitHub **不再支持**用密码直接 `git push`，必须使用 PAT 或 SSH。

---

## 2. 方式一：新建本地仓库 → 推送到远程新仓库

这是最常用、推荐的方式。**从头开始初始化本地仓库**。

### 第1步：在 GitHub 上创建新仓库

1. 登录 [github.com](https://github.com)
2. 点击右上角 **"+" → New repository**
3. 填写：
   - **Repository name**：仓库名（如 `my-project`）
   - **Description**：可选描述
   - **Public / Private**：根据需要选择
   - **❌ 不要勾选** "Initialize this repository with a README"
4. 点击 **"Create repository"**

创建后你会看到类似这样的页面：

```
…or create a new repository on the command line
echo "# my-project" >> README.md
git init
git add README.md
git commit -m "first commit"
git branch -M main
git remote add origin https://github.com/用户名/仓库名.git
git push -u origin main
```

**记下你的仓库 URL**：`https://github.com/用户名/仓库名.git`

### 第2步：在本地项目目录初始化仓库

```bash
# 进入你的项目文件夹
cd /c/Users/你的名字/Desktop/my-project

# 初始化 Git 仓库
git init
```

### 第3步：创建 .gitignore（非常重要！）

在项目根目录创建 `.gitignore` 文件，排除不需要上传的文件：

```bash
# 创建并编辑 .gitignore
# 可以用记事本/VSCode 创建，内容如下：
```

**.gitignore 模板（根据项目修改）：**

```gitignore
# Python
__pycache__/
*.pyc
*.pyo

# 数据文件
*.npy
*.h5
*.zip
*.tar.gz

# 模型权重
*.pth
*.pt
*.ckpt
*.h5

# 日志
*.log
logs/

# IDE 配置
.idea/
.vscode/
*.swp

# 系统文件
Thumbs.db
.DS_Store
desktop.ini

# 环境/虚拟环境
.env
venv/
.venv/

# 预训练权重
pretrained/

# 输出目录（根据项目调整）
output/
snapshots/
checkpoints/

# 大型二进制文件
*.bin
*.exe
```

### 第4步：添加文件并提交

```bash
# 添加所有文件（.gitignore 中排除的不会添加）
git add .

# 查看暂存状态（确认添加了正确的文件）
git status

# 提交
git commit -m "Initial commit: 项目描述"
```

> **💡 小技巧**：如果不想一次添加所有文件，可以逐个添加：
> ```bash
> git add src/main.py src/utils.py README.md
> ```
> 或用交互式选择：
> ```bash
> git add -p
> ```

### 第5步：关联远程仓库并推送

```bash
# 关联远程仓库
git remote add origin https://github.com/用户名/仓库名.git

# 重命名默认分支为 main（GitHub 默认使用 main）
git branch -M main

# 推送到 GitHub（首次使用 -u 建立关联）
git push -u origin main
```

### ✅ 第6步：验证

去 GitHub 页面刷新，确认代码已上传成功。

---

## 3. 方式二：已有本地仓库 → 推送到已有远程仓库

**场景**：本地已经有 git 仓库（`git init` 过了），GitHub 上也有已存在的仓库。

### 第1步：确保本地有 `.gitignore`

```bash
# 检查是否已有
cat .gitignore
```

如果没有，用 [方式一的第3步](#第3步创建-gitignore非常重要) 创建一个。

### 第2步：清理暂存区（如果之前已经 add 了不需要的文件）

```bash
# 如果之前 git add . 过，先清空暂存区
git rm -r --cached .
```

### 第3步：选择文件并提交

```bash
# 方式A：用 .gitignore 过滤后添加所有
git add .
git status          # 确认只有需要的文件被添加

# 方式B：手动添加指定的核心文件
git add *.py *.md configs/
git add src/ utils/
git add .gitignore

# 提交
git commit -m "提交说明"
```

### 第4步：关联远程仓库并推送

```bash
# 如果还没有关联过远程仓库
git remote add origin https://github.com/用户名/仓库名.git

# 如果之前关联错了，先移除再重新添加
git remote remove origin
git remote add origin https://github.com/用户名/仓库名.git

# 推送到 GitHub
git branch -M main
git push -u origin main
```

**⚠️ 远程已有历史记录，本地是全新仓库时：**

如果远程仓库已有文件（比如 README），需要先拉取合并：

```bash
git pull origin main --allow-unrelated-histories
# 解决冲突后
git push -u origin main
```

---

## 4. 常见问题

### ❌ `git push` 要求输入用户名密码

**原因**：没有配置 Personal Access Token。

**解决**：使用 PAT 作为密码，详见 [第5节](#5-附github-personal-access-token-配置)。

### ❌ 提示 "remote origin already exists"

```bash
git remote remove origin
git remote add origin https://github.com/用户名/仓库名.git
```

### ❌ 不想上传的文件被 add 了

```bash
# 从暂存区移除（不会删除本地文件）
git rm -r --cached large_file.pth data/train.npy

# 然后更新 .gitignore，添加对应规则
# 再重新提交
```

### ❌ 提交后发现忘了加文件

```bash
git add 忘记的文件.py
git commit --amend --no-edit    # 合并到上一次提交
```

### ❌ 推送上去了但发现 .gitignore 没生效

```bash
# .gitignore 对已经被 git 追踪的文件无效
# 需要先移除追踪
git rm -r --cached 具体文件名

# 然后重新 add + commit
git add .
git commit -m "fix: apply gitignore"
```

### ❌ 想看看哪些文件会被推送

```bash
# 查看已暂存（将要被提交）的文件
git status

# 提交后再推送前确认
git log --oneline -1     # 查看最后一次提交
git show --stat          # 查看提交包含的文件
```

---

## 5. 附：GitHub Personal Access Token 配置

### 创建 PAT

1. 登录 GitHub → 右上角头像 → **Settings**
2. 左侧菜单 → **Developer settings**
3. **Personal access tokens → Tokens (classic)**
4. 点击 **"Generate new token → Generate new token (classic)"**
5. 填写信息：
   - **Note**：随便写，如 "my-pc-git-push"
   - **Expiration**：选 "No expiration" 或 "90 days"
   - **Scopes**：勾选 `repo`（完整控制私有仓库）即可
6. 点击底部 **"Generate token"**
7. **⚠️ 立即复制保存这个 token！**（关掉页面就再也看不到了）

### 使用 PAT

#### 方式 A：每次手动输入（不推荐）

```bash
git push -u origin main
# Username: 你的GitHub用户名
# Password: 粘贴 PAT（粘贴时不会显示，直接回车）
```

#### 方式 B：缓存凭据（推荐，一次配置长期有效）

```bash
# 启用 Git 凭据管理器（Git for Windows 自带）
git config --global credential.helper manager-core

# 然后第一次推送时会弹出窗口输入用户名和 PAT
# 输入一次后就缓存了，后续不再需要输入
```

#### 方式 C：在远程 URL 中嵌入 PAT（快速但不太安全，仅用于脚本）

```bash
git remote set-url origin https://用户名:PAT@github.com/用户名/仓库名.git
# 例如：
git remote set-url origin https://hhhpudd:ghp_xxxxxxxxxxxx@github.com/hhhpudd/sixmmamba90.8.git
```

---

## 完整速查流程（最简版）

```bash
# 1. 进项目目录
cd /c/Users/你的名字/Desktop/my-project

# 2. 初始化
git init

# 3. 创建 .gitignore（非常重要）
#    用 VSCode/记事本创建，写上要排除的文件

# 4. 添加 + 提交
git add .
git commit -m "Initial commit"

# 5. 关联远程 + 推送
git remote add origin https://github.com/用户名/仓库名.git
git branch -M main
git push -u origin main
```

**总共 5 步，5 条命令（第3步是创建文件）。** 以后更新只需要：

```bash
git add .
git commit -m "更新说明"
git push
```

---

> **教程版本**：v1.0 | **适用环境**：Windows + Git Bash + GitHub
