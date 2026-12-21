using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net.Http;
using System.Reflection;
using System.Text;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Json = System.Collections.Generic.Dictionary<string,object>;

namespace OurNotes {
static class Local {
    internal static readonly JavaScriptSerializer Codec = new JavaScriptSerializer { MaxJsonLength = 16000000 };
    internal static string Get(this Json o, string key) {
        object v;
        return o != null && o.TryGetValue(key, out v) ? Convert.ToString(v) : "";
    }
    internal static Json[] Rows(this Json o, string key) {
        return o.ContainsKey(key) && o[key] is System.Collections.IList ? ((System.Collections.IList)o[key]).Cast<Json>().ToArray() : new Json[0];
    }
    internal static Json Read(string file) { return Codec.Deserialize<Json>(File.ReadAllText(file)); }
    internal static string Root, Version;
    internal static string FindProject() {
        string app = AppDomain.CurrentDomain.BaseDirectory;
        using (var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("Namecard.Source"))
        using (var zip = new ZipArchive(stream)) {
            string tag = zip.Entries.First().FullName.Split('/')[0];
            Version = tag.Substring("OurNotes-Namecard-v".Length);
            string extracted = Path.Combine(app,tag);
            var locations = new List<string>{app};
            var folder = new DirectoryInfo(app);
            if (folder.Name=="release" && folder.Parent!=null && folder.Parent.Name=="outputs")
                locations.Add(folder.Parent.Parent.FullName);
            locations.Add(extracted);
            foreach (var dir in locations) {
                string manifest = Path.Combine(dir,"RELEASE_FILES.json");
                if (File.Exists(manifest) && Read(manifest).Get("version")==Version &&
                    File.Exists(Path.Combine(dir,"launch_studio.py"))) return dir;
            }
            if (Directory.Exists(extracted))
                throw new IOException("现有目录不是完整的匹配版本。请将 EXE 放到空目录再打开。");
            // Extract into a new directory. Never merge with existing user data.
            foreach (var item in zip.Entries) {
                string path = Path.GetFullPath(Path.Combine(app,item.FullName));
                if (!path.StartsWith(extracted+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))
                    throw new IOException("发布包路径异常");
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                item.ExtractToFile(path,false);
            }
            return extracted;
        }
    }
    internal static string Launch() {
        string python=Path.Combine(Root,@".venv\Scripts\python.exe");
        string config=Path.Combine(Root,"profiles","desktop.local.json");
        if (!File.Exists(config)) config=Path.Combine(Root,"profiles","runtime.local.json");
        if (!File.Exists(python) && File.Exists(config)) python=Read(config).Get("python");
        if (!Path.IsPathRooted(python) || !File.Exists(python))
            throw new Exception("先按安装说明准备 Python、游戏素材和库存。完成后点「连接」。");
        var info=new ProcessStartInfo(python,"-B -X utf8 launch_studio.py --no-open") {
            UseShellExecute=false,CreateNoWindow=true,WorkingDirectory=Root,
            RedirectStandardOutput=true,RedirectStandardError=true,
            StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8
        };
        using (var proc=Process.Start(info)) {
            var output=proc.StandardOutput.ReadToEndAsync();
            var errors=proc.StandardError.ReadToEndAsync();
            if (!proc.WaitForExit(30000)) throw new Exception("启动超时，请先检查后台日志");
            if (proc.ExitCode!=0) throw new Exception("启动失败，请检查 Python 环境和 outputs/logs/studio。\n"+errors.Result.Trim());
            string url=output.Result.Trim();
            Uri address=new Uri(url);
            if (url!="http://127.0.0.1:"+address.Port) throw new Exception("后台地址无效");
            return url;
        }
    }
}
public sealed class Studio : Form {
    static readonly Color Ink=Color.FromArgb(28,48,65), Teal=Color.FromArgb(0,116,112),
        Mist=Color.FromArgb(236,242,245), Gray=Color.FromArgb(73,96,115);
    readonly HttpClient http=new HttpClient(new HttpClientHandler{AllowAutoRedirect=false,UseProxy=false});
    readonly Timer timer=new Timer{Interval=1200};
    readonly ComboBox profiles=Choice(), styles=Choice(), quality=Choice(), scope=Choice();
    readonly NumericUpDown start=Number(0,86400,0,1), seconds=Number(.2m,20,5,1),
        count=Number(1,9,3,0), budget=Number(1,200,200,0), fps=Number(.1m,10,1,1);
    readonly PictureBox target=Photo(), result=Photo();
    readonly CheckedListBox frames=new CheckedListBox{Dock=DockStyle.Fill,CheckOnClick=true,BorderStyle=BorderStyle.None,IntegralHeight=false};
    readonly ProgressBar meter=new ProgressBar{Dock=DockStyle.Fill,Maximum=1000};
    readonly Label status=Note("连接本机工作台…"), file=Note("导入图片或视频，也可以拖入文件"),
        legend=Note("先生成预览，再勾选要制作的画面。"), info=Note(""), modeInfo=Note("");
    readonly Button connect=Btn("连接"), open=Btn("选择图片或视频"), run=Btn("生成离线预览",true),
        stop=Btn("停止任务"), save=Btn("导出所选"), approve=Btn("确认所选预览"), play=Btn("实装到模拟器",true),
        guide=Btn("安装说明"), report=Btn("复制排错信息"), compare=Btn("查看对照"), restore=Btn("打开任务");
    readonly ToolTip tip=new ToolTip();
    static readonly string[] Codes={"portrait_card","silhouette","portrait_color","portrait_words","portrait_bust"};
    string url="",token="",lastView="",approved="",job="",imageKey="";
    Json state=new Json();
    Json[] devices=new Json[0];
    bool busy, online, painting;
    string StyleCode {get{return styles.SelectedIndex<0?"":Codes[styles.SelectedIndex];}}
    string Stage {get{return state.Get("status");}}
    bool Running {get{return Stage=="planning" || Stage=="executing";}}
    string Sha {get{return state.Get("manifest_sha256");}}
    int[] Selected {get{return frames.CheckedIndices.Cast<int>().ToArray();}}
    string Selection {get{return job+":"+Sha+":"+String.Join(",",Selected);}}
    static ComboBox Choice(){return new ComboBox{Dock=DockStyle.Fill,DropDownStyle=ComboBoxStyle.DropDownList,FlatStyle=FlatStyle.Flat};}
    static NumericUpDown Number(decimal min,decimal max,decimal value,int places) {
        return new NumericUpDown{Dock=DockStyle.Fill,Minimum=min,Maximum=max,Value=value,
            DecimalPlaces=places,Increment=places==0?1:.1m,BorderStyle=BorderStyle.FixedSingle};
    }
    static PictureBox Photo(){return new PictureBox{Dock=DockStyle.Fill,BackColor=Color.White,SizeMode=PictureBoxSizeMode.Zoom,Cursor=Cursors.Hand};}
    static Label Note(string s){return new Label{Text=s,ForeColor=Ink,Dock=DockStyle.Fill,TextAlign=ContentAlignment.MiddleLeft,AutoEllipsis=true,UseMnemonic=false};}
    static Button Btn(string s,bool primary=false) {
        var b=new Button{Text=s,Dock=DockStyle.Fill,BackColor=primary?Teal:Color.White,
            ForeColor=primary?Color.White:Ink,FlatStyle=FlatStyle.Flat,Cursor=Cursors.Hand,Margin=new Padding(3,4,3,4)};
        b.FlatAppearance.BorderSize=0;
        b.FlatAppearance.MouseOverBackColor=primary?Color.FromArgb(0,137,129):Color.FromArgb(209,232,233);
        b.FlatAppearance.MouseDownBackColor=primary?Ink:Color.FromArgb(160,205,208);
        return b;
    }
    static TableLayoutPanel Grid(int[] cols,params int[] rows) {
        var t=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=cols.Length,RowCount=rows.Length,Margin=Padding.Empty};
        foreach(int n in cols)t.ColumnStyles.Add(new ColumnStyle(n>0?SizeType.Absolute:SizeType.Percent,Math.Abs(n)));
        foreach(int n in rows)t.RowStyles.Add(new RowStyle(n>0?SizeType.Absolute:SizeType.Percent,Math.Abs(n)));
        return t;
    }
    static void Put(TableLayoutPanel g,Control c,int x,int y,int span=1){
        g.Controls.Add(c,x,y);if(span>1)g.SetColumnSpan(c,span);
    }
    public Studio(){
        Text="Our Notes  ·  名片拼贴工作台";
        Font=new Font("Microsoft YaHei UI",10);
        AutoScaleMode=AutoScaleMode.Dpi;AutoScaleDimensions=new SizeF(96,96);
        StartPosition=FormStartPosition.CenterScreen;BackColor=Mist;ForeColor=Ink;
        MinimumSize=new Size(960,660);ClientSize=new Size(1180,742);
        var page=Grid(new[]{-100},64,-100,6,44);Controls.Add(page);
        var head=Grid(new[]{-100,108,108,88},-100);head.BackColor=Ink;head.Padding=new Padding(18,8,14,8);
        var brand=Note("OUR NOTES    /    名片拼贴工作台");brand.Font=new Font(Font.FontFamily,15,FontStyle.Bold);
        brand.ForeColor=Color.White;Put(head,brand,0,0);Put(head,guide,1,0);Put(head,restore,2,0);Put(head,connect,3,0);
        Put(page,head,0,0);
        var body=Grid(new[]{282,-100},-100);body.Padding=new Padding(14,12,14,8);Put(page,body,0,1);
        var left=Grid(new[]{-50,-50},38,43,29,34,29,34,44,29,34,28,34,30,34,-100,49);
        left.Padding=new Padding(10,4,10,10);left.BackColor=Color.FromArgb(220,232,237);
        Put(body,left,0,0);Put(left,file,0,0,2);Put(left,open,0,1,2);
        Put(left,Note("库存与设备"),0,2,2);Put(left,profiles,0,3,2);
        Put(left,Note("拼贴方式"),0,4,2);Put(left,styles,0,5,2);Put(left,modeInfo,0,6,2);
        Put(left,Note("起点（秒）"),0,7);Put(left,Note("时长（秒）"),1,7);Put(left,start,0,8);Put(left,seconds,1,8);
        Put(left,Note("最多张数"),0,9);Put(left,Note("剪影帧率"),1,9);Put(left,count,0,10);Put(left,fps,1,10);
        Put(left,Note("剪影层数"),0,11);Put(left,Note("精度与取景"),1,11);Put(left,budget,0,12);
        Put(left,quality,1,12);Put(left,scope,0,13,2);Put(left,run,0,14,2);
        quality.Items.AddRange(new[]{"快速","标准","精细"});quality.SelectedIndex=1;
        scope.Items.AddRange(new[]{"自动提取主体","保留完整画面"});scope.SelectedIndex=0;
        var right=Grid(new[]{-50,-50},36,-66,40,-34,48);right.Padding=new Padding(12,0,0,0);Put(body,right,1,0);
        Put(right,Note("01    原始画面"),0,0);Put(right,Note("02    名片预览    ·    点击放大"),1,0);
        Put(right,target,0,1);Put(right,result,1,1);Put(right,legend,0,2,2);
        Put(right,frames,0,3);var details=Grid(new[]{-100},-100,44);details.Padding=new Padding(10,0,0,0);
        Put(details,info,0,0);var extra=Grid(new[]{-50,-50},-100);Put(details,extra,0,1);
        Put(extra,compare,0,0);Put(extra,report,1,0);Put(right,details,1,3);
        var actions=Grid(new[]{110,-100,-100,-100},-100);Put(right,actions,0,4,2);
        Put(actions,stop,0,0);Put(actions,save,1,0);Put(actions,approve,2,0);Put(actions,play,3,0);
        Put(page,meter,0,2);status.Padding=new Padding(16,0,16,0);Put(page,status,0,3);
        styles.Items.AddRange(new[]{"增强人像","黑白剪影","色面发束  ·  仅预览","文字发束  ·  仅预览","上半身拼贴  ·  仅预览"});
        styles.SelectedIndex=1;
        styles.SelectedIndexChanged+=delegate{ControlsState();};
        profiles.SelectedIndexChanged+=delegate{ControlsState();};
        AllowDrop=true;
        DragEnter+=(s,e)=>{if(open.Enabled && e.Data.GetDataPresent(DataFormats.FileDrop))e.Effect=DragDropEffects.Copy;};
        DragDrop+=async(s,e)=>{if(open.Enabled) await Guard(()=>Upload(((string[])e.Data.GetData(DataFormats.FileDrop))[0]));};
        foreach(var box in new[]{target,result})box.Click+=delegate{Zoom(box);};
        Wire();ControlsState();
    }

    void Wire(){
        Shown+=async delegate{await Guard(Connect);};
        connect.Click+=async delegate{await Guard(Connect);};
        guide.Click+=delegate{
            using(var f=new Form{Text="安装与配置",Size=new Size(850,650),StartPosition=FormStartPosition.CenterParent}){
                var t=new TextBox{Multiline=true,ReadOnly=true,Dock=DockStyle.Fill,ScrollBars=ScrollBars.Vertical,BackColor=Color.White,Font=Font};
                t.Text=("工程目录  "+Local.Root+"\n\n"+File.ReadAllText(Path.Combine(Local.Root,"README.md"))+
                    "\n\n"+File.ReadAllText(Path.Combine(Local.Root,"docs","SETUP.md"))).Replace("\r","").Replace("\n","\r\n");
                f.Controls.Add(t);f.ShowDialog(this);
            }
        };
        open.Click+=async delegate{
            using(var d=new OpenFileDialog{Filter="图片或视频|*.jpg;*.jpeg;*.png;*.bmp;*.webp;*.mp4;*.mov;*.webm;*.avi"}){
                if(d.ShowDialog(this)==DialogResult.OK)await Guard(()=>Upload(d.FileName));
            }
        };
        restore.Click+=async delegate{
            using(var d=new OpenFileDialog{InitialDirectory=Path.Combine(Local.Root,"outputs","studio"),Filter="任务状态|state.json"}){
                if(d.ShowDialog(this)==DialogResult.OK)await Guard(()=>Fetch(new DirectoryInfo(Path.GetDirectoryName(d.FileName)).Name));
            }
        };
        run.Click+=async delegate{await Guard(Generate);};
        stop.Click+=async delegate{await Guard(async()=>{await Request("/api/stop",new{id=job});await Fetch(job);});};
        timer.Tick+=async delegate{if(Running && !busy)await Guard(()=>Fetch(job),true);};
        save.Click+=async delegate{await Guard(Export);};
        report.Click+=async delegate{await Guard(async()=>{
            Clipboard.SetText(Encoding.UTF8.GetString(await Bytes("/api/job/"+job+"/report",null)));
            Message("排错报告已复制，分享前请复核。");
        });};
        compare.Click+=async delegate{await Guard(async()=>{await ExportOffline("comparison");});};
        frames.SelectedIndexChanged+=async delegate{if(!painting && frames.SelectedIndex>=0) await Inspect();};
        frames.ItemCheck+=delegate{if(!painting){approved="";BeginInvoke((Action)ControlsState);}};
        approve.Click+=async delegate{await Guard(async()=>{
            string key=Selection;
            if(!Ask("已逐张检查勾选的 "+Selected.Length+" 张预览和遮挡？\n确认后仍需单独点击实装。"))return;
            var next=await Request("/api/approve",new{id=job,indices=Selected,sha=Sha});
            await Display(next);
            if(key==Selection && Stage=="approved")approved=key;
        });};
        play.Click+=async delegate{await Guard(async()=>{
            if(Stage!="approved" || approved!=Selection || Selected.Length==0)return;
            var device=(Json)state["device"];
            if(!Ask("将在 "+device.Get("account")+"  ("+device.Get("address")+")  新建并保存 "+Selected.Length+
                " 张名片。\n请核对目标 Set、空位和预览，确认已了解游戏规则及账号风险。\n现在开始实装？"))return;
            approved="";await Display(await Request("/api/execute",new{id=job,sha=Sha,indices=Selected}));
        });};
        FormClosing+=(s,e)=>{if(Running && !Ask("关闭窗口后后台任务仍会继续。确定关闭？"))e.Cancel=true;};
        FormClosed+=delegate{timer.Dispose();http.Dispose();tip.Dispose();};
    }
    bool Ask(string msg){return MessageBox.Show(this,msg,Text,MessageBoxButtons.YesNo,MessageBoxIcon.Question,
        MessageBoxDefaultButton.Button2)==DialogResult.Yes;}
    void Zoom(PictureBox box){
        if(box.Image==null)return;
        using(var f=new Form{Text=Text,WindowState=FormWindowState.Maximized,BackColor=Ink,KeyPreview=true}){
            var pic=Photo();pic.Image=box.Image;pic.BackColor=Ink;pic.Click+=delegate{f.Close();};
            f.Controls.Add(pic);f.KeyDown+=(s,e)=>{if(e.KeyCode==Keys.Escape)f.Close();};f.ShowDialog(this);
        }
    }
    void Message(string s){status.Text=s.Replace("\n"," ");tip.SetToolTip(status,s);}
    void ControlsState(){
        bool idle=online && !busy && !Running, video=state.Get("media_type")=="video", silhouette=StyleCode=="silhouette";
        bool offline=Stage=="offline_ready", ready=Stage=="approved" || Stage=="preview_ready";
        connect.Enabled=!busy; restore.Enabled=open.Enabled=idle;
        run.Enabled=idle && job!="" && profiles.SelectedIndex>=0 && (silhouette || portraits);
        profiles.Enabled=styles.Enabled=idle;
        start.Enabled=idle && video;seconds.Enabled=start.Enabled && !silhouette;
        count.Enabled=start.Enabled && styles.SelectedIndex<=1;
        fps.Enabled=start.Enabled && silhouette;scope.Enabled=quality.Enabled=budget.Enabled=idle && silhouette;
        modeInfo.Text=!silhouette&&!portraits?"请按安装说明准备人像组件":silhouette?"按轮廓生成黑底与白纸拼贴":styles.SelectedIndex==0?"实装用已校准素材，最多 200 层":"仅生成本地对照，不会操作游戏";
        frames.Enabled=idle && ready;report.Enabled=idle && job!="";
        bool selected=idle && ready && Selected.Length>0;
        bool matched=selected && profiles.SelectedIndex>=0 && state["device"] is Json &&
            ((Json)state["device"]).Get("file")==devices[profiles.SelectedIndex].Get("file") &&
            ((Json)state["options"]).Get("style")==StyleCode;
        if(!matched && !busy)approved="";
        save.Text=offline?"保存成品":"导出所选";save.Enabled=selected || (idle && offline);
        approve.Enabled=matched && Selected.All(seen.Contains) && approved!=Selection;
        play.Enabled=matched && approved==Selection && Stage=="approved";
        stop.Enabled=online && !busy && Running;
        foreach(var b in new[]{run,play})b.BackColor=b.Enabled?Teal:Color.FromArgb(202,215,222);
        compare.Enabled=idle && offline;compare.Text="保存对照";
    }
    async Task Guard(Func<Task> action,bool polling=false){
        if(busy || IsDisposed)return;
        busy=true;ControlsState();
        try{await action();}
        catch(Exception e){
            if(IsDisposed)return;
            approved="";
            Message(e.GetBaseException().Message);
            if(!polling)MessageBox.Show(this,e.GetBaseException().Message,Text,MessageBoxButtons.OK,MessageBoxIcon.Information);
        }
        finally{busy=false;if(!IsDisposed)ControlsState();}
    }
    async Task<byte[]> Bytes(string path,HttpContent body){
        using(var req=new HttpRequestMessage(body==null?HttpMethod.Get:HttpMethod.Post,url+path)){
            if(body!=null){req.Content=body;req.Headers.Add("X-Studio-Token",token);}
            using(var res=await http.SendAsync(req)){
                var data=await res.Content.ReadAsByteArrayAsync();
                if(!res.IsSuccessStatusCode)throw new Exception(Local.Codec.Deserialize<Json>(Encoding.UTF8.GetString(data)).Get("error"));
                return data;
            }
        }
    }
    static HttpContent Payload(object x){return new StringContent(Local.Codec.Serialize(x),Encoding.UTF8,"application/json");}
    async Task<Json> Request(string path,object value=null){
        var data=await Bytes(path,value==null?null:Payload(value));
        return Local.Codec.Deserialize<Json>(Encoding.UTF8.GetString(data));
    }
    bool portraits;
    async Task Connect(){
        online=false;approved="";Message("正在连接本机服务…");
        url=await Task.Run(()=>Local.Launch());
        var boot=await Request("/api/bootstrap");
        if(boot.Get("version")!=Local.Version)throw new Exception("服务和客户端版本不匹配");
        token=boot.Get("token");devices=boot.Rows("profiles");portraits=boot.Get("portrait_available")=="True";
        profiles.Items.Clear();
        foreach(var d in devices)profiles.Items.Add(d.Get("account")+"  /  "+d.Get("file"));
        if(devices.Length==1)profiles.SelectedIndex=0;
        styles.SelectedIndex=portraits?0:1;
        online=true;timer.Start();
        Message(devices.Length==0?"尚未发现账号库存，请按安装说明准备后重新连接。":"已连接  ·  "+Local.Version+"    生成预览不会操作模拟器。");
        lastView="";
        string active=boot.Get("active");
        if(active!="")await Fetch(active);
        else if(job!="")await Fetch(job);
    }
    async Task Upload(string path){
        if(new FileInfo(path).Length>200L*1024*1024)throw new Exception("文件不能超过 200 MiB");
        Message("正在导入…");
        using(var content=new StreamContent(File.OpenRead(path))){
            content.Headers.Add("X-File-Name",Uri.EscapeDataString(Path.GetFileName(path)));
            await Display(Local.Codec.Deserialize<Json>(Encoding.UTF8.GetString(await Bytes("/api/upload",content))));
        }
    }
    async Task Generate(){
        var d=devices[profiles.SelectedIndex];
        var opts=new{style=StyleCode,quality=new[]{"quick","standard","detail"}[quality.SelectedIndex],
            subject=scope.SelectedIndex==0?"auto":"whole",max_layers=(int)budget.Value,
            start_seconds=start.Value,duration=seconds.Value,max_frames=(int)count.Value,fps=fps.Value};
        if(state.Get("execution_attempted")=="True"){
            if(!Ask("该任务已尝试实装。仅复制输入另建预览？原有实装记录会保留。"))return;
            await Display(await Request("/api/fork",new{id=job}));
        }
        approved="";await Display(await Request("/api/generate",new{id=job,profile=d.Get("file"),options=opts}));
    }
    async Task Fetch(string id){
        if(!System.Text.RegularExpressions.Regex.IsMatch(id,"^[a-f0-9]{32}$"))throw new Exception("无效任务编号");
        await Display(await Request("/api/job/"+id));
    }
    string Media(string path){
        return "/media/"+job+"/"+String.Join("/",path.Replace('\\','/').Split('/').Select(Uri.EscapeDataString));
    }
    string Offline(string what){return state.Get("work")+"/"+((Json)state["offline"]).Get(what);}
    async Task ExportOffline(string what){
        string name=Offline(what);
        await Download(Path.GetFileName(name),()=>Bytes(Media(name),null));
    }
    async Task Export(){
        if(Stage=="offline_ready"){await ExportOffline("preview");return;}
        await Download("namecard-previews.zip",()=>Bytes("/api/export",Payload(new{id=job,indices=Selected,sha=Sha})));
    }
    async Task Download(string name,Func<Task<byte[]>> get){
        using(var dialog=new SaveFileDialog{FileName=name,Filter="输出文件|*"+Path.GetExtension(name)}){
            if(dialog.ShowDialog(this)!=DialogResult.OK)return;
            var bytes=await get();File.WriteAllBytes(dialog.FileName,bytes);Message("已保存到 "+dialog.FileName);
        }
    }

    static void ReplaceImage(PictureBox box,Image value){
        var old=box.Image;box.Image=value;if(old!=null)old.Dispose();
    }
    async Task LoadPicture(PictureBox box,string path,string key,string hash=""){
        var bytes=await Bytes(Media(path),null);
        if(IsDisposed || key!=imageKey)return;
        if(hash!="")using(var sha=System.Security.Cryptography.SHA256.Create()){
            if(BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-","").ToLowerInvariant()!=hash)
                throw new Exception("预览已改变，请重新生成");
        }
        using(var stream=new MemoryStream(bytes))
        using(var src=Image.FromStream(stream))ReplaceImage(box,new Bitmap(src));
    }
    readonly HashSet<int> seen=new HashSet<int>();
    async Task Inspect(){
        int i=frames.SelectedIndex;
        string key=imageKey=Guid.NewGuid().ToString();
        seen.Remove(i);ControlsState();
        ReplaceImage(target,null);ReplaceImage(result,null);
        try{
            var frame=state.Rows("frames")[i];
            await Task.WhenAll(LoadPicture(target,frame.Get("target"),key),
                LoadPicture(result,frame.Get("preview"),key,frame.Get("preview_sha256")));
            if(imageKey==key)seen.Add(i);
        }catch(Exception e){if(imageKey==key)Message("图片读取失败  "+e.Message);}
        if(!IsDisposed)ControlsState();
    }
    async Task Display(Json next){
        state=next;job=state.Get("id");file.Text=state.Get("source_name");tip.SetToolTip(file,file.Text);
        meter.Value=Math.Max(0,Math.Min(1000,(int)(1000*Convert.ToDouble(state.ContainsKey("progress")?state["progress"]:0))));
        string[] logs=state.ContainsKey("logs")?((System.Collections.IList)state["logs"]).Cast<object>().Select(Convert.ToString).ToArray():new string[0];
        string message=state.Get("error");if(message=="")message=state.Get("progress_message");
        if(message=="")message=logs.LastOrDefault()??"";
        Message((Running?(Stage=="planning"?"正在生成":"正在实装")+"  "+meter.Value/10+"%    ":"")+message);
        if(Running || Stage=="failed" || Stage=="stopped" || Stage=="interrupted")info.Text=String.Join("\n",logs.Reverse().Take(3));
        string view=job+"_"+state.Get("revision")+"_"+Sha+"_"+(Stage=="approved"?"preview_ready":Stage);
        if(lastView==view)return;
        if(state.ContainsKey("device") && state["device"] is Json){
            var current=(Json)state["device"];
            profiles.SelectedIndex=Array.FindIndex(devices,d=>d.Get("file")==current.Get("file"));
            styles.SelectedIndex=Array.IndexOf(Codes,((Json)state["options"]).Get("style"));
        }
        lastView=view;approved="";seen.Clear();painting=true;frames.Items.Clear();
        painting=false;imageKey=view;ReplaceImage(target,null);ReplaceImage(result,null);
        bool video=state.Get("media_type")=="video";
        legend.Text="生成完成后在此选择画面。";
        if(Stage=="uploaded"){
            info.Text=video?"视频按起点和张数选帧。":"选择拼贴方式后生成预览。";
            if(!video && Path.GetExtension(state.Get("source")).ToLowerInvariant()!=".webp")
                await LoadPicture(target,state.Get("source"),view);
        }else if(Stage=="offline_ready"){
            Json o=(Json)state["offline"];
            legend.Text="仅预览    /    "+o.Get("count")+" 帧    ·    最多 "+o.Get("max_layers")+" 层";
            info.Text=video?"保存成品或对照视频后，用本地播放器查看。":"切换至增强人像重新生成可实装的名片。";
            if(!video){
                await LoadPicture(result,Offline("preview"),view);
                if(Path.GetExtension(state.Get("source")).ToLowerInvariant()!=".webp")
                    await LoadPicture(target,state.Get("source"),view);
            }
        }else if(Stage=="preview_ready" || Stage=="approved" || Stage=="completed"){
            var rows=state.Rows("frames");var device=(Json)state["device"];
            legend.Text=(Stage=="completed"?"已完成":"逐张查看并勾选要制作的画面")+"    /    "+device.Get("file")+"    ·    "+rows.Length+" 张";
            info.Text=rows.Length==0?"":rows[0].Get("warning");
            painting=true;
            foreach(var f in rows)frames.Items.Add(String.Format("  {0:00}     {1:0.00} 秒      {2} 层",frames.Items.Count+1,f["time"],f["layers"]),rows.Length==1);
            if(rows.Length>0)frames.SelectedIndex=0;
            painting=false;
            if(rows.Length>0)await Inspect();
        }
    }
    [STAThread]
    public static void Main(){
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        try{
            Local.Root=Local.FindProject();
            Application.Run(new Studio());
        }catch(Exception e){MessageBox.Show(e.Message,"Our Notes 启动失败");}
    }
}
}
