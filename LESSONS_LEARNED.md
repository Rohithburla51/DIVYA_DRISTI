\# Lessons Learned - 23 Critical Engineering Insights



\## Memory Management

1\. Never load full large TIF into RAM — use windowed rasterio reads

2\. Never set num\_workers > 2 on 16GB RAM systems

3\. Never set prefetch\_factor > 2

4\. Never allocate full-TIF prediction arrays



\## Training Optimization

5\. Never run compute\_iou() inside training loop

6\. Use torch.amp.autocast("cuda") for PyTorch 2.6+

7\. batch\_size=8 causes VRAM overflow on 4GB GPU

8\. persistent\_workers=True causes memory buildup



\[... continue with all 23 lessons from your context ...]

