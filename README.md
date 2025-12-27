# Portfolio Website - Setup Guide

This is the source code for my professional portfolio website hosted on GitHub Pages.

## Quick Start

### Option 1: Deploy to GitHub Pages (Recommended)

1. **Create a new GitHub repository:**
   - Go to GitHub and create a new repository named `Peaceout21.github.io`
   - Make it public
   - Don't initialize with README (we already have files)

2. **Initialize and push this directory:**
   ```bash
   cd /Users/arjun/Documents/portfolio-site
   git init
   git add .
   git commit -m "Initial portfolio website

   🤖 Generated with Claude Code

   Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
   git branch -M main
   git remote add origin https://github.com/Peaceout21/Peaceout21.github.io.git
   git push -u origin main
   ```

3. **Enable GitHub Pages:**
   - Go to repository Settings → Pages
   - Source: Deploy from a branch
   - Branch: `main` / `(root)`
   - Click Save

4. **Wait 2-3 minutes**, then visit: `https://Peaceout21.github.io`

### Option 2: Preview Locally (Optional)

To preview the site locally before deploying:

1. **Install Jekyll** (if not already installed):
   ```bash
   gem install bundler jekyll
   ```

2. **Create a Gemfile:**
   ```ruby
   source "https://rubygems.org"
   gem "github-pages", group: :jekyll_plugins
   ```

3. **Install dependencies:**
   ```bash
   bundle install
   ```

4. **Run local server:**
   ```bash
   bundle exec jekyll serve
   ```

5. **Visit:** `http://localhost:4000`

## File Structure

```
portfolio-site/
├── index.md                    # Homepage
├── case-studies/
│   ├── kawa-space.md          # Kawa Space case study
│   ├── truecaller.md          # Truecaller case study
│   └── gpt2-from-scratch.md   # GPT-2 tutorial
├── _config.yml                 # Jekyll configuration
└── README.md                   # This file
```

## Customization

### Changing the Theme

Edit `_config.yml` and change the `theme` line:

```yaml
# Current theme
theme: minima

# Try these alternatives:
# theme: jekyll-theme-minimal
# theme: jekyll-theme-cayman
# theme: jekyll-theme-architect
```

Browse all themes: https://pages.github.com/themes/

### Adding Your Resume

1. Add your PDF resume to a `resume/` folder:
   ```bash
   mkdir resume
   cp ~/path/to/your/resume.pdf resume/ARJUN_DEBNATH_2025_Resume.pdf
   ```

2. Commit and push:
   ```bash
   git add resume/
   git commit -m "Add resume PDF"
   git push
   ```

### Adding Google Analytics (Optional)

1. Create a Google Analytics account and get your tracking ID
2. Edit `_config.yml`:
   ```yaml
   google_analytics: UA-XXXXXXXXX-X
   ```

## Content Updates

### Updating Case Studies

Simply edit the markdown files in `case-studies/` and push:

```bash
git add case-studies/
git commit -m "Update case study content"
git push
```

Changes will be live in 1-2 minutes.

### Adding New Case Studies

1. Create a new markdown file in `case-studies/`
2. Add a link to it from `index.md`
3. Commit and push

## Troubleshooting

### Site not showing up

- Check repository name is exactly `Peaceout21.github.io`
- Verify GitHub Pages is enabled in Settings → Pages
- Wait 5 minutes after initial setup

### Styling looks broken

- Ensure `_config.yml` has a valid theme
- Try switching to `theme: minima` (most reliable)

### Links not working

- Use relative paths: `./case-studies/kawa-space.md`
- Not absolute paths: `/case-studies/kawa-space.md` (won't work in subdirectories)

## Next Steps

1. **Deploy to GitHub** (see Option 1 above)
2. **Add your resume PDF** to the `resume/` folder
3. **Customize the theme** in `_config.yml`
4. **Share your portfolio** on LinkedIn!

## Technologies Used

- **GitHub Pages:** Free static site hosting
- **Jekyll:** Static site generator (automatic with GitHub Pages)
- **Markdown:** Easy-to-edit content format

---

Built with ❤️ using GitHub Pages and Jekyll.
