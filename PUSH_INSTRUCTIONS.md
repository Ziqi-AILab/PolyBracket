# 推送 PolyBracket 代码包（改名已完成，只剩推送）

我查了线上仓库状态：

```
https://api.github.com/repos/Ziqi-AILab/PolyBracket
name              PolyBracket        ✅ 已改名
default_branch    main
size              1273 KB            ← 已经有旧内容
pushed_at         2026-10-11         ← 旧的一次推送
license           null               ← 还没设许可证
description       null               ← About 还是空的
topics            []                 ← 还没打标签
```

因为仓库里**已有旧内容**，直接 `git init + push` 会被拒绝。下面给两个方案，推荐 A（保留提交历史）。

---

## 方案 A（推荐）：克隆 → 覆盖 → 提交 → 推送

```powershell
cd D:\deepseek
git clone git@github.com:Ziqi-AILab/PolyBracket.git PolyBracket-sync
cd PolyBracket-sync
```

把新代码包的全部内容覆盖进去（**不含 `.git`**）：

```powershell
robocopy D:\deepseek\paper104\repo . /MIR /XD .git /NFL /NDL /NJH /NJS
```

> `robocopy` 是 Windows 自带的，`/MIR` 会镜像同步（会删掉旧文件），`/XD .git` 保证不覆盖版本库。
> 退出码 1–3 表示成功同步，不是报错。

提交并推送：

```powershell
git add -A
git commit -m "PolyBracket: code release for separating repeat-unit syntax from constitutional isomerism"
git push origin main
```

---

## 方案 B（更简单，但丢失历史）

```powershell
cd D:\deepseek\paper104\repo
git init -b main
git add .
git commit -m "PolyBracket: code release for separating repeat-unit syntax from constitutional isomerism"
git remote add origin git@github.com:Ziqi-AILab/PolyBracket.git
git push -u origin main --force
```

`--force` 会覆盖远端历史。旧内容只是同一项目的早期快照，覆盖通常没问题。

---

## 前置：安装 git（本机还没有）

```powershell
winget install --id Git.Git -e --source winget
```

装完**重开终端**，`git --version` 确认。

首次提交需要身份：

```powershell
git config --global user.name "Ziqi Wang"
git config --global user.email "Ziqi.Wang21@student.xjtlu.edu.cn"
```

---

## 推送后在仓库页面上补三样

1. **About 描述**
   ```
   Code for "Separating repeat-unit syntax from constitutional isomerism in polymer SMILES representations" (Chem. Commun. 2026)
   ```

2. **Topics**（About 右上角齿轮）
   ```
   polymer-informatics  smiles  contrastive-learning  polymer-language-model
   isomer-discrimination  representation-learning
   ```

3. **License 显示**：仓库根目录已有 `LICENSE`（MIT），GitHub 会自动识别；若没显示，进 Settings → 确认许可证识别。

---

## 常见问题

| 现象 | 处理 |
|---|---|
| `Permission denied (publickey)` | `ssh -T git@github.com` 测试；不通就改 HTTPS：`git remote set-url origin https://github.com/Ziqi-AILab/PolyBracket.git`，用 Personal Access Token 认证 |
| `! [rejected] ... fetch first` | 说明远端有新提交：`git pull --rebase origin main` 后再 push |
| `robocopy` 后 `git status` 一片删除 | 正常，`/MIR` 会把旧文件删掉；确认 `git diff --stat` 无误后再 commit |
| 想回滚 | 推送前先 `git tag backup-before-release`，需要时 `git reset --hard backup-before-release` |
