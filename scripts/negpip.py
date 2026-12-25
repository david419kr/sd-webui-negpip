import gradio as gr
import torch
import re
import json
from torch import nn, einsum
from einops import rearrange, repeat
from inspect import isfunction
from modules.ui import versions_html
from packaging import version
from functools import wraps

classic = forge = reforge = False
try:
    import ldm.modules.attention as atm
    forge = False
except:
    #forge
    try:
        from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
        from backend.nn.flux import attention, fp16_fix
        forge = True
    except:
        classic = True

reforge = "reForge" in versions_html()

import torch.nn.functional as F
import modules.ui
import modules
from modules import prompt_parser, devices
from modules import shared
from modules.script_callbacks import CFGDenoiserParams, on_cfg_denoiser, on_ui_settings

debug = False
debug_p = False

OPT_ACT = "negpip_active"
OPT_HIDE = "negpip_hide"

NEGPIP_T = "customscript/negpip.py/txt2img/Active/value"
NEGPIP_I = "customscript/negpip.py/img2img/Active/value"
CONFIG = shared.cmd_opts.ui_config_file

with open(CONFIG, 'r', encoding="utf-8") as json_file:
    ui_config = json.load(json_file)

startup_t = ui_config[NEGPIP_T] if NEGPIP_T in ui_config else None
startup_i = ui_config[NEGPIP_I] if NEGPIP_I in ui_config else None
active_t = "Active" if startup_t else "Not Active"
active_i = "Active" if startup_i else "Not Active"

opt_active = getattr(shared.opts,OPT_ACT, True)
opt_hideui = getattr(shared.opts,OPT_HIDE, False)

minusgetter = r'\(([^(:)]*):\s*-[\d]+(\.[\d]+)?(?:\s*)\)'

COND_KEY_C = "crossattn"
COND_KEY_V = "vector"

ANIMA_HOOK_STATE = {"patched": False}

class Script(modules.scripts.Script):
    def __init__(self):
        self.active = False
        self.conds = None
        self.unconds = None
        self.conlen = []   
        self.unlen = []
        self.contokens = []   
        self.untokens = []
        self.hr = False
        self.x = None

        self.ipa = None

        self.enable_rp_latent = False
        self.modeltype = "SD"
        self.anima_patched = False
        
    def title(self):
        return "NegPiP"

    def show(self, is_img2img):
        return modules.scripts.AlwaysVisible

    infotext_fields = None
    paste_field_names = []

    def ui(self, is_img2img):    
        with InputAccordion(startup_i if is_img2img else startup_t, label=self.title(), visible = not opt_hideui) as active:
            toggle = gr.Button(elem_id="switch_default", value=f"Toggle startup with Active(Now:{startup_i if is_img2img else startup_t}), Needs Restart to Apply", variant="primary")

        def f_toggle(is_img2img):
            key = NEGPIP_I if is_img2img else NEGPIP_T

            with open(CONFIG, 'r', encoding="utf-8") as json_file:
                data = json.load(json_file)
            data[key] = not data.get(key, False)

            with open(CONFIG, 'w', encoding="utf-8") as json_file:
                json.dump(data, json_file, indent=4) 

            return gr.update(value = f"Toggle startup Active(Now:{data[key]})")

        toggle.click(fn=f_toggle,inputs=[gr.Checkbox(value = is_img2img, visible = False)],outputs=[toggle])

        moss_v_scaling = gr.Slider(
            minimum=0.0, maximum=2.0, value=1.0, step=0.1,
            label="MOSS V-Scaling",
            info="MOSS only: 0 = standard NegPiP, 1 = direct signed weight, 2 = squared magnitude with the sign preserved.",
            visible=not opt_hideui,
        )

        self.infotext_fields = [
                (active, "NegPiP Active"),
                (moss_v_scaling, "NegPiP V-Scaling"),
        ]

        for _,name in self.infotext_fields:
            self.paste_field_names.append(name)

        return [active, moss_v_scaling]

    def process_batch(self, p, active, moss_v_scaling=1.0, **kwargs):
        unload(self,p)
        self.__init__()
        flag = False

        if getattr(shared.opts,OPT_HIDE, False) and not getattr(shared.opts,OPT_ACT, False):
            resetpcache(p)
            return
        elif not active:
            resetpcache(p)
            return

        resetpcache(p)

        self.rpscript = None
        #get infomation of regponal prompter
        from modules.scripts import scripts_txt2img
        for script in scripts_txt2img.alwayson_scripts:
            if "rp.py" in script.filename:
                self.rpscript = script

        self.hrp, self.hrn = hr_dealer(p)

        self.active = active
        self.batch = p.batch_size
        # old call, hasattr(shared.sd_model,"conditioner"), no longer works on forge backend, but forge backend provides its own way to do this.
        self.isxl = p.sd_model.is_sdxl
        
        # if you want to change other things to be more mnemonic to the current backend, here's the pprint calls i used to figure all this out in my initial port.
        # lllyasviel should really document this stuff. it's a nice backend! but he hasn't told any of us how to use it.
        #pprint(dir(p))
        #pprint(dir(p.sd_model))
        #pprint(dir(p.sd_model.forge_objects.unet))
        #pprint(dir(p.sd_model.forge_objects.clip))
        #pprint(dir(p.sd_model.forge_objects.clip.tokenizer))
        #pprint(p.sd_model.is_sdxl)
        
        self.rev = p.sampler_name in ["DDIM", "PLMS", "UniPC"]
        if forge or reforge or classic: self.rev =  not self.rev 
        self.modeltype = modeltype = "SD"
         
        if forge:
            if type(p.sd_model).__name__ == "ZImage":
                engine = getattr(p.sd_model, "text_processing_engine_qwen", None)
                if engine is None:
                    engine = p.sd_model.text_processing_engine_gemma
                tokenizer = getattr(engine, "tokenize_line", lambda line: (None, len(engine.tokenize(line))))
                self.modeltype = modeltype = "ZImage"
                input = SdConditioning([""], width=p.width, height=p.height)
                engine(input)
            elif type(p.sd_model).__name__ == "Anima":
                self.modeltype = modeltype = "Anima"
            elif type(p.sd_model).__name__ == "MOSSImage":
                from negpip_moss import MossNegPiP
                self.modeltype = "MOSSImage"
                if not MossNegPiP.any_weighted(p.sd_model, p):
                    self.active = False
                    return
                self.moss_negpip = MossNegPiP(p.sd_model, moss_v_scaling)
                self.moss_negpip.install()
                p.extra_generation_params["NegPiP Active"] = True
                p.extra_generation_params["NegPiP V-Scaling"] = self.moss_negpip.v_scaling
                print(f"NegPiP enable, MOSS-Image (flyfront 0570f23, V-Scaling={self.moss_negpip.v_scaling})")
                return
            elif hasattr(p.sd_model, "text_processing_engine_l"):
                tokenizer = p.sd_model.text_processing_engine_l.tokenize_line
            else:
                tokenizer = p.sd_model.text_processing_engine.tokenize_line
            if "flux" in str(type(p.sd_model.forge_objects.unet.model.diffusion_model)):
                self.modeltype = modeltype = "flux"  
                
        else:
            tokenizer = shared.sd_model.conditioner.embedders[0].tokenize_line if self.isxl else shared.sd_model.cond_stage_model.tokenize_line

        if modeltype == "Anima":
            self.active = active
            setup_anima_hooks(self, p)
            print("NegPiP enable, Anima")
            p.extra_generation_params.update({
                "NegPiP Active":active,
            })
            return

        def getshedulednegs(scheduled,prompts):
            output = []
            nonlocal flag
            for i, batch_shedule in enumerate(scheduled):
                stepout = []
                seps = None
                if self.rpscript:
                    if hasattr(self.rpscript,"seps"):
                        seps = self.rpscript.seps
                    self.enable_rp_latent = seps == "AND"

                for step,prompt in batch_shedule:
                    sep_prompts = prompt.split(seps) if seps else [prompt]
                    padd = 0
                    padtextweight = []
                    for sep_prompt in sep_prompts:
                        minusmatches = re.finditer(minusgetter, sep_prompt)
                        minus_targets = []
                        textweights = []
                        for minusmatch in minusmatches:
                            minus_targets.append(minusmatch.group().replace("(","").replace(")",""))

                            prompts[i] = prompts[i].replace(minusmatch.group(),"")
                        minus_targets = [x.split(":") for x in minus_targets]
                        #print(minus_targets)
                        for text,weight in minus_targets:
                            weight = float(weight)
                            if text == "BREAK": continue
                            if weight <= 0:
                                textweights.append([text,weight])
                                flag = True
                        padtextweight.append([padd,textweights])
                        tokens, tokensnum = tokenizer(sep_prompt)
                        padd = tokensnum // 75 + 1 + padd
                    stepout.append([step,padtextweight])
                output.append(stepout)
            return output
      
        
        scheduled_p = prompt_parser.get_learned_conditioning_prompt_schedules(p.prompts,p.steps)
        scheduled_np = prompt_parser.get_learned_conditioning_prompt_schedules(p.negative_prompts,p.steps)

        if self.hrp: scheduled_hr_p = prompt_parser.get_learned_conditioning_prompt_schedules(p.hr_prompts,p.hr_second_pass_steps if p.hr_second_pass_steps > 0 else p.steps)
        if self.hrn: scheduled_hr_np = prompt_parser.get_learned_conditioning_prompt_schedules(p.hr_negative_prompts,p.hr_second_pass_steps if p.hr_second_pass_steps > 0 else p.steps)

        nip = getshedulednegs(scheduled_p,p.prompts)
        pin = getshedulednegs(scheduled_np,p.negative_prompts)

        if self.hrp: hr_nip = getshedulednegs(scheduled_hr_p,p.hr_prompts)
        if self.hrn: hr_pin = getshedulednegs(scheduled_hr_np,p.hr_negative_prompts)

        cond_key = COND_KEY_C

        def conddealer(targets):
            conds =[]
            start = None
            end = None
            if modeltype == "flux":
                strength = []
                for target in targets:
                    input = SdConditioning([f"({target[0]}:{-target[1]})"], width=p.width, height=p.height)
                    with devices.autocast():
                        cond = prompt_parser.get_learned_conditioning(shared.sd_model,input,p.steps)
                    cond_data = cond[0][0].cond
                    token, tokenlen = tokenizer(target[0])
                    conds.append(cond_data[cond_key][0:tokenlen + 1, :]) 
                    strength.extend([target[1]]*(cond_data.shape[0]))
                conds = torch.cat(conds,0).unsqueeze(0)
                conds = conds.repeat(self.batch,1,1)
                self.strength = strength
                return conds, conds.shape[1]
               
            if modeltype == "ZImage":
                strength = []
                for target in targets:
                    input = SdConditioning([f"({target[0]}:{-target[1]})"], width=p.width, height=p.height)
                    with devices.autocast():
                        cond = prompt_parser.get_learned_conditioning(shared.sd_model,input,p.steps)
                    cond_data = cond[0][0].cond
                    conds.append(cond_data[3:-5, :])
                    strength.extend([target[1]]*(cond_data.shape[0]-8))
                conds = torch.cat(conds,0).unsqueeze(0)
                conds = conds.repeat(self.batch,1,1)
                self.strength = strength
                return conds, conds.shape[1]
                
            for target in targets:
                strength = []
                input = SdConditioning([f"({target[0]}:{-target[1]})"], width=p.width, height=p.height)
                with devices.autocast():
                    cond = prompt_parser.get_learned_conditioning(shared.sd_model,input,p.steps)
                cond_data = cond[0][0].cond
                if start is None: start = cond_data[0:1, :] if not self.isxl else cond_data[cond_key][0:1, :]
                if end is None: end = cond_data[-1:, :] if not self.isxl else cond_data[cond_key][-1:, :]
                token, tokenlen = tokenizer(target[0])
                conds.append(cond_data[1:tokenlen +2,:] if not self.isxl else cond_data[cond_key][1:tokenlen +2, :]) 
            conds = torch.cat(conds, 0)

            # conds = torch.split(conds, 75, dim=0)
            # condsout = []
            # condcount = []
            # for cond in conds:
            #     condcount.append(cond.shape[0])
            #     repeat = 0 if cond.shape[0] == 75 else 75 - cond.shape[0]
            #     cond = torch.cat((start,cond,end.repeat(repeat + 1,1)),0)
            #     condsout.append(cond)
            conds = conds.unsqueeze(0)
            return conds.repeat(self.batch,1,1), conds.shape[1]

        def calcconds(targetlist):
            outconds = []
            for batch in targetlist:
                stepconds = []
                for step, regions in batch:
                    regionconds = []
                    for region, targets in regions:
                        if targets:
                            conds, contokens = conddealer(targets)
                            regionconds.append([region, conds, contokens])
                        else:
                            regionconds.append([region, None, None])
                    stepconds.append([step,regionconds])
                outconds.append(stepconds)
            return outconds
            
        self.conds_all = calcconds(nip)
        self.unconds_all = calcconds(pin)

        if self.hrp: self.hr_conds_all = calcconds(hr_nip)
        if self.hrn: self.hr_unconds_all = calcconds(hr_pin)

        #print(self.conds_all)
        #print(self.unconds_all)

        resetpcache(p)
        
        def calcsets(A, B):
            return A // B if A % B == 0 else A // B + 1

        self.conlen = calcsets(tokenizer(p.prompts[0])[1],75)
        self.unlen = calcsets(tokenizer(p.negative_prompts[0])[1],75)

        if not flag:
            self.active = False
            unload(self,p)
            return   

        if not hasattr(self,"negpip_dr_callbacks"):
            self.negpip_dr_callbacks = on_cfg_denoiser(self.denoiser_callback)

        #disable hookforward if hookfoward in regional prompter is eanble. 
        #negpip operation is treated in regional prompter

        already_hooked = False
        if self.rpscript is not None and hasattr(self.rpscript,"hooked"):already_hooked = self.rpscript.hooked

        if not already_hooked:
            if forge:
                if modeltype == "flux":
                    self.handle = hook_forwards_f(self, p.sd_model.forge_objects.unet.model) 
                elif modeltype == "ZImage":
                    self.handle = hook_forwards_z(self, p.sd_model.forge_objects.unet.model) 
                else:
                    self.handle = hook_forwards(self, p.sd_model.forge_objects.unet.model) 
            else:
                self.handle = hook_forwards(self, p.sd_model.model.diffusion_model)

        print(f"NegPiP enable, Positive:{self.conds_all[0][0][1][0][2]},Negative:{self.unconds_all[0][0][1][0][2]}")

        p.extra_generation_params.update({
            "NegPiP Active":active,
        })

    def postprocess(self, p, processed, *args):
        unload(self,p)
        self.conds_all = None
        self.unconds_all = None
       
    def denoiser_callback(self, params: CFGDenoiserParams):
        if debug: print("denoiser_callback",params.sampling_step, params.text_cond.shape)
        if self.modeltype in ("Anima", "MOSSImage"):
            return

        if self.active:
            if self.x is None: self.x = params.x.shape
            if self.x != params.x.shape: self.hr = True

            self.latenti = 0 

            condslist = []
            tokenslist = []
            conds = self.hr_conds_all if self.hrp and self.hr else  self.conds_all
            if conds is not None:
                for step, regions in conds[0]:
                    #print(" ", step,params.sampling_step)
                    if step >= params.sampling_step + 2:
                        for region, conds, tokens in regions:
                            condslist.append(conds)
                            tokenslist.append(tokens)
                            if debug: print(f"current:{params.sampling_step + 2},selected:{step}")
                        break
                self.conds = condslist
                self.contokens = tokenslist

            uncondslist = []
            untokenslist = []
            unconds = self.hr_unconds_all if self.hrn and self.hr else  self.unconds_all
            if unconds is not None:
                for step, regions  in unconds[0]:
                    if step >= params.sampling_step + 2:
                        for region, unconds, untokens in regions:
                            uncondslist.append(unconds)
                            untokenslist.append(untokens)
                            break

                self.unconds = uncondslist
                self.untokens = untokenslist
                
            global pn, count
            #pn = False if forge or reforge or classic else True
            pn = True
            count = 0
        
        if self.modeltype == "flux" and self.conds:
            self.orig_tokens = params.text_cond[COND_KEY_C].shape[1]
            params.text_cond[COND_KEY_C] = torch.cat([params.text_cond[COND_KEY_C],self.conds[0]],1)

        if self.modeltype == "ZImage" and self.conds:
            self.orig_tokens = params.text_cond.shape[1] - 5
            params.text_cond = torch.cat([params.text_cond[:,:-5,:],self.conds[0],params.text_cond[:,-5:,:]],1)
            
from pprint import pprint

def unload(self,p):
    if getattr(self, "moss_negpip", None) is not None:
        self.moss_negpip.restore()
        self.moss_negpip = None
    if getattr(self, "anima_patched", False) or ANIMA_HOOK_STATE.get("patched", False):
        restore_anima_hooks(self, p)

    if hasattr(self,"handle"):
        if forge:
            if self.modeltype == "flux":
                hook_forwards_f(self, p.sd_model.forge_objects.unet.model, remove=True)   
            elif self.modeltype == "ZImage":
                hook_forwards_z(self, p.sd_model.forge_objects.unet.model, remove=True)
            elif self.modeltype == "Anima":
                hook_forwards_a(self, p.sd_model.forge_objects.unet.model, remove=True)
            else:
                hook_forwards(self, p.sd_model.forge_objects.unet.model, remove=True)
        else:
            hook_forwards(self, p.sd_model.model.diffusion_model, remove=True)
        del self.handle

# helper functions from LDM
def exists(val):
    return val is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

def hook_forward(self, module):
    def forward(x, context=None, mask=None, value=None, additional_tokens=None, *args, **kwargs):
        if debug: print(" x.shape:",x.shape,"context.shape:",context.shape,"self.contokens",self.contokens,"self.untokens",self.untokens)
        
        def sub_forward(x, context, mask, additional_tokens, conds,contokens,unconds,untokens, latent = None):
            if debug: print(" x.shape[0]:",x.shape[0],"batch:",self.batch *2)
            
            if x.shape[0] == self.batch *2:
                if debug: print(" x.shape[0] == self.batch *2")
            
                if self.rev:
                    contn,contp = context.chunk(2)
                    ixn,ixp = x.chunk(2)
                else:
                    contp,contn =  context.chunk(2)
                    ixp,ixn = x.chunk(2)  #x[0:self.batch,:,:],x[self.batch:,:,:]
                
                if conds is not None:
                    if contp.shape[0] != conds.shape[0]:
                        conds = conds.expand(contp.shape[0],-1,-1)
                    contp = torch.cat((contp,conds),1)
                if unconds is not None:
                    if contn.shape[0] != unconds.shape[0]:
                        unconds = unconds.expand(contn.shape[0],-1,-1)
                    contn =  torch.cat((contn,unconds),1)
                
                xp = main_forward(self, module, ixp,contp,value,mask,additional_tokens,contokens,args,kwargs)
                xn = main_forward(self, module, ixn,contn,value,mask,additional_tokens,untokens,args,kwargs)
            
                out = torch.cat([xn,xp]) if self.rev else torch.cat([xp,xn])
                return out

            elif latent is not None:
                if debug:print(" latent is not None")
                if latent:
                    conds = conds if conds is not None else None
                else:
                    conds = unconds if unconds is not None else None
                if conds is not None:
                    if context.shape[0] != conds.shape[0]:
                        conds = conds.expand(context.shape[0],-1,-1)
                    context = torch.cat([context,conds],1)
                
                tokens = contokens if contokens is not None else untokens

                out = main_forward(self, module, x,context,value,mask,additional_tokens,tokens,args,kwargs)
                return out

            else:
                if debug:
                    print(" Else")
                    print(context.shape[1] , self.conlen,self.unlen)

                tokens = []
                concon = counter(self.isxl)
                if debug: print(concon)
                if context.shape[1] == self.conlen * 77 and concon:
                    if conds is not None:
                        if context.shape[0] != conds.shape[0]:
                            conds = conds.expand(context.shape[0],-1,-1)
                        context = torch.cat([context,conds],1)
                        tokens = contokens
                elif context.shape[1] == self.unlen * 77 and concon:
                    if unconds is not None:
                        if context.shape[0] != unconds.shape[0]:
                            unconds = unconds.expand(context.shape[0],-1,-1)
                        context = torch.cat([context,unconds],1)
                        tokens = untokens
                out = main_forward(self, module, x,context,value,mask,additional_tokens,tokens,args,kwargs)
                return out

        if self.enable_rp_latent:
            if len(self.conds) - 1 >= self.latenti:
                out = sub_forward(x, context, mask, additional_tokens, self.conds[self.latenti],self.contokens[self.latenti],None,None ,latent = True)
                self.latenti += 1
            else:
                out = sub_forward(x, context, mask, additional_tokens, None,None,self.unconds[0],self.untokens[0], latent = False)
                self.latenti = 0
            return out
        else:
            if self.conds is not None and self.unconds is not None and len(self.conds) > 0 and len(self.unconds) > 0:
                return sub_forward(x, context, mask, additional_tokens, self.conds[0],self.contokens[0],self.unconds[0],self.untokens[0])
            else:
                return sub_forward(x, context, mask, additional_tokens, None,None,None,None)
    
    return forward

count = 0
pn = True

def counter(isxl):
    global count, pn
    count += 1

    limit = 70 if isxl else 16
    outpn = pn

    if count == limit:
        pn = not pn
        count = 0
    return outpn

def main_forward2(self, module, x, context, mask, additional_tokens, tokens, args, kwargs):
    h = module.heads
    context = context.to(x.dtype)
    q = module.to_q(x)

    context = default(context, x)
    k = module.to_k(context)
    v = module.to_v(context)
    if debug: print(h,context.shape,q.shape,k.shape,v.shape)

    _, _, dim_head = q.shape
    dim_head //= h
    scale = dim_head ** -0.5

    q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))
    sim = einsum('b i d, b j d -> b i j', q, k) * scale

    if self.active:
        if tokens:
            for token in tokens:
                start = (v.shape[1]//77 - len(tokens)) * 77
                #print("v.shape:",v.shape,"start:",start+1,"stop:",start+token)
                v[:,start+1:start+token,:] = -v[:,start+1:start+token,:] 

    if exists(mask):
        mask = rearrange(mask, 'b ... -> b (...)')
        max_neg_value = -torch.finfo(sim.dtype).max
        mask = repeat(mask, 'b j -> (b h) () j', h=h)
        sim.masked_fill_(~mask, max_neg_value)

    attn = sim.softmax(dim=-1)
    #print(h,context.shape,q.shape,k.shape,v.shape,attn.shape)
    out = einsum('b i j, b j d -> b i d', attn, v)

    out = rearrange(out, '(b h) n d -> b n (h d)', h=h)

    return module.to_out(out)

def main_forward(self, attn, x, context, value = None ,mask = None, temb = None, tokens = [], args = None, kwargs = None):
        q = attn.to_q(x)
        context = context.to(x.dtype)
        context = default(context, x)
        k = attn.to_k(context)
        if value is not None:
            v = attn.to_v(value)
            del value
        else:
            v = attn.to_v(context)

        if self.active:
            if tokens:
                #print(tokens, v.shape)
                #print("v.shape:",v.shape,"start:",tokens+1)
                v[:,-tokens:,:] = -v[:,-tokens:,:] 

        out = attention_function(q, k, v, attn.heads, mask)
        return attn.to_out(out)
    

def attention_function(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False):
    if skip_reshape:
        b, _, _, dim_head = q.shape
    else:
        b, _, dim_head = q.shape
        dim_head //= heads
        q, k, v = map(
            lambda t: t.view(b, -1, heads, dim_head).transpose(1, 2),
            (q, k, v),
        )

    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
    out = (
        out.transpose(1, 2).reshape(b, -1, heads * dim_head)
    )
    return out

def hook_forwards(self, root_module: torch.nn.Module, remove=False):
    for name, module in root_module.named_modules():
        if "attn2" in name and module.__class__.__name__ == "CrossAttention":
            module.forward = hook_forward(self, module)
            if remove:
                del module.forward

def hook_forwards_f(self, root_module: torch.nn.Module, remove=False):
    for name, module in root_module.named_modules():
        if "double_blocks" in name and module.__class__.__name__ == "DoubleStreamBlock":
            module.forward = hook_forward_f_d(self, module)
            if remove:
                del module.forward

        if "single_blocks" in name and module.__class__.__name__ == "SingleStreamBlock":
                    module.forward = hook_forward_f_s(self, module)
                    if remove:
                        del module.forward

def hook_forwards_z(self, root_module: torch.nn.Module, remove=False):
    for name, module in root_module.named_modules():
        if "layers" in name and module.__class__.__name__ == "JointAttention":
            module.forward = hook_forward_f_z(self, module)
            if remove:
                del module.forward

def hook_forwards_a(self, root_module: torch.nn.Module, remove=False):
    from backend.nn.anima import SelfCrossAttention

    original_forward = ANIMA_HOOK_STATE.get("orig_attention_forward", getattr(self, "anima_orig_attention_forward", None))

    if remove:
        restore_anima_attention_hook(SelfCrossAttention, original_forward)
        return

    current_forward = SelfCrossAttention.forward

    if getattr(current_forward, "_negpip_anima_attention_hook", False):
        self.anima_attention_class = SelfCrossAttention
        self.anima_orig_attention_forward = getattr(current_forward, "_negpip_original", current_forward)
        return

    if getattr(current_forward, "_couple", False) and hasattr(SelfCrossAttention, "couple_orig_forward"):
        couple_original = SelfCrossAttention.couple_orig_forward
        if not getattr(couple_original, "_negpip_anima_attention_hook", False):
            SelfCrossAttention.couple_orig_forward = hook_forward_a(self, couple_original)
        self.anima_attention_class = SelfCrossAttention
        self.anima_orig_attention_forward = getattr(couple_original, "_negpip_original", couple_original)
        return

    self.anima_attention_class = SelfCrossAttention
    self.anima_orig_attention_forward = current_forward
    SelfCrossAttention.forward = hook_forward_a(self, current_forward)

def resetpcache(p):
    cache_names = ("cached_c", "cached_uc", "cached_hr_c", "cached_hr_uc")
    for name in cache_names:
        empty_cache = [None, None, None]
        if hasattr(p, name):
            setattr(p, name, empty_cache.copy())
        for cls in type(p).__mro__:
            if hasattr(cls, name):
                setattr(cls, name, empty_cache.copy())


class SdConditioning(list):
    def __init__(self, prompts, is_negative_prompt=False, width=None, height=None, copy_from=None):
        super().__init__()
        self.extend(prompts)

        if copy_from is None:
            copy_from = prompts

        self.is_negative_prompt = is_negative_prompt or getattr(copy_from, 'is_negative_prompt', False)
        self.width = width or getattr(copy_from, 'width', None)
        self.height = height or getattr(copy_from, 'height', None)

def ext_on_ui_settings():
    # [setting_name], [default], [label], [component(blank is checkbox)], [component_args]debug_level_choices = []
    negpip_options = [
        (OPT_HIDE, False, "Hide in Txt2Img/Img2Img tab(Reload UI required)"),
        (OPT_ACT, True, "Active(Effective when Hide is Checked)",),
    ]
    section = ('negpip', "NegPiP")

    for cur_setting_name, *option_info in negpip_options:
        shared.opts.add_option(cur_setting_name, shared.OptionInfo(*option_info, section=section))

on_ui_settings(ext_on_ui_settings)

def hr_dealer(p):
    if not hasattr(p, "hr_prompts"):
        p.hr_prompts = None
    if not hasattr(p, "hr_negative_prompts"):
        p.hr_negative_prompts = None

    return bool(p.hr_prompts), bool(p.hr_negative_prompts )

def hook_forward_f_d(self, module):
    def double_s_forward(img, txt, vec, pe):
        img_mod1_shift, img_mod1_scale, img_mod1_gate, img_mod2_shift, img_mod2_scale, img_mod2_gate = module.img_mod(vec)

        img_modulated = module.img_norm1(img)
        img_modulated = (1 + img_mod1_scale) * img_modulated + img_mod1_shift
        del img_mod1_shift, img_mod1_scale
        img_qkv = module.img_attn.qkv(img_modulated)
        del img_modulated

        # img_q, img_k, img_v = rearrange(img_qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        B, L, _ = img_qkv.shape
        H = module.num_heads
        D = img_qkv.shape[-1] // (3 * H)
        img_q, img_k, img_v = img_qkv.view(B, L, 3, H, D).permute(2, 0, 3, 1, 4)
        del img_qkv

        img_q, img_k = module.img_attn.norm(img_q, img_k, img_v)

        txt_mod1_shift, txt_mod1_scale, txt_mod1_gate, txt_mod2_shift, txt_mod2_scale, txt_mod2_gate = module.txt_mod(vec)
        del vec

        txt_modulated = module.txt_norm1(txt)

        txt_modulated = (1 + txt_mod1_scale) * txt_modulated + txt_mod1_shift
        
        del txt_mod1_shift, txt_mod1_scale
        txt_qkv = module.txt_attn.qkv(txt_modulated)
        del txt_modulated

        B, L, _ = txt_qkv.shape
        txt_q, txt_k, txt_v = txt_qkv.view(B, L, 3, H, D).permute(2, 0, 3, 1, 4)
        del txt_qkv

        if self.contokens:
            txt_v[:,:,self.orig_tokens:self.orig_tokens + self.contokens[0],:] = -txt_v[:,:,self.orig_tokens:self.orig_tokens + self.contokens[0],:] 

        txt_q, txt_k = module.txt_attn.norm(txt_q, txt_k, txt_v)

        q = torch.cat((txt_q, img_q), dim=2)
        del txt_q, img_q
        k = torch.cat((txt_k, img_k), dim=2)
        del txt_k, img_k
        v = torch.cat((txt_v, img_v), dim=2)
        del txt_v, img_v

        attn = attention(q, k, v, pe=pe)
        del pe, q, k, v
        txt_attn, img_attn = attn[:, :txt.shape[1]], attn[:, txt.shape[1]:]

        del attn

        img = img + img_mod1_gate * module.img_attn.proj(img_attn)
        del img_attn, img_mod1_gate
        img = img + img_mod2_gate * module.img_mlp((1 + img_mod2_scale) * module.img_norm2(img) + img_mod2_shift)
        del img_mod2_gate, img_mod2_scale, img_mod2_shift

        txt = txt + txt_mod1_gate * module.txt_attn.proj(txt_attn)
        del txt_attn, txt_mod1_gate
        txt = txt + txt_mod2_gate * module.txt_mlp((1 + txt_mod2_scale) * module.txt_norm2(txt) + txt_mod2_shift)
        del txt_mod2_gate, txt_mod2_scale, txt_mod2_shift

        txt = fp16_fix(txt)

        return img, txt
    
    return double_s_forward


def hook_forward_f_s(self, module):
    def single_s_forward(x, vec, pe):
            mod_shift, mod_scale, mod_gate = module.modulation(vec)
            del vec
            x_mod = (1 + mod_scale) * module.pre_norm(x) + mod_shift
            del mod_shift, mod_scale
            qkv, mlp = torch.split(module.linear1(x_mod), [3 * module.hidden_size, module.mlp_hidden_dim], dim=-1)
            del x_mod

            # q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
            qkv = qkv.view(qkv.size(0), qkv.size(1), 3, module.num_heads, module.hidden_size // module.num_heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)
            del qkv
            if self.contokens:
                v[:,:,self.orig_tokens:self.orig_tokens + self.contokens[0],:] = -v[:,:,self.orig_tokens:self.orig_tokens + self.contokens[0],:]
            q, k = module.norm(q, k, v)

            attn = attention(q, k, v, pe=pe)
            del q, k, v, pe
            output = module.linear2(torch.cat((attn, module.mlp_act(mlp)), dim=2))
            del attn, mlp

            x = x + mod_gate * output
            del mod_gate, output

            x = fp16_fix(x)

            return x
    
    return single_s_forward

def hook_forward_f_z(self, module):
    from backend.nn.lumina import JointAttention
    from backend.memory_management import xformers_enabled
    if xformers_enabled():
        from backend.attention import attention_xformers as attention_function_z
    else:
        from backend.attention import attention_pytorch as attention_function_z

    hook_self = self

    def joint_atten_forward(x: torch.Tensor, x_mask: torch.Tensor, freqs_cis: torch.Tensor, transformer_options={}) -> torch.Tensor:
        bsz, seqlen, _ = x.shape

        xq, xk, xv = torch.split(
            module.qkv(x),
            [
                module.n_local_heads * module.head_dim,
                module.n_local_kv_heads * module.head_dim,
                module.n_local_kv_heads * module.head_dim,
            ],
            dim=-1,
        )

        xq = xq.view(bsz, seqlen, module.n_local_heads, module.head_dim)
        xk = xk.view(bsz, seqlen, module.n_local_kv_heads, module.head_dim)
        xv = xv.view(bsz, seqlen, module.n_local_kv_heads, module.head_dim)

        if hook_self.contokens:
            start, end = hook_self.orig_tokens, hook_self.orig_tokens + hook_self.conds[0].shape[1]
            strength_tensor = torch.tensor(hook_self.strength, device=xv.device, dtype=xv.dtype)
            strength_tensor = strength_tensor.view(1, -1, 1, 1)
            #print(start,end,strength_tensor)
            xv[:, start:end, :, :] = xv[:, start:end, :, :]*strength_tensor

        xq = module.q_norm(xq)
        xk = module.k_norm(xk)

        xq = JointAttention.apply_rotary_emb(xq, freqs_cis=freqs_cis)
        xk = JointAttention.apply_rotary_emb(xk, freqs_cis=freqs_cis)

        n_rep = module.n_local_heads // module.n_local_kv_heads
        if n_rep >= 1:
            xk = xk.unsqueeze(3).repeat(1, 1, 1, n_rep, 1).flatten(2, 3)
            xv = xv.unsqueeze(3).repeat(1, 1, 1, n_rep, 1).flatten(2, 3)
        
        output = attention_function_z(xq.movedim(1, 2), xk.movedim(1, 2), xv.movedim(1, 2), module.n_local_heads, x_mask, skip_reshape=True, transformer_options=transformer_options)

        return module.out(output)
    
    return joint_atten_forward

def build_anima_negpip_mask(text_processing_engine, line, token_length, device, dtype):
    if hasattr(text_processing_engine.t5_tokenizer, "tokenize_with_weights"):
        mode = text_processing_engine.emphasis.name
        chunks = text_processing_engine.t5_tokenizer.tokenize_with_weights(line, disable_weights=mode == "None")
        multipliers = [1.0 if mode == "Ignore" else weight for chunk in chunks for _, weight in chunk]
    else:
        chunks = text_processing_engine.tokenize_line(line)
        multipliers = []
        for chunk in chunks:
            multipliers.extend(getattr(chunk, "t5_multipliers", []))

    if len(multipliers) == 0:
        return torch.ones(token_length, device=device, dtype=dtype)

    weights = torch.tensor(multipliers, device=device, dtype=dtype)
    ones = torch.ones_like(weights)
    mask = torch.where(weights < 0, -ones, ones)

    if mask.shape[0] < token_length:
        mask = F.pad(mask, (0, token_length - mask.shape[0]), value=1.0)
    elif mask.shape[0] > token_length:
        mask = mask[:token_length]

    return mask

def hook_get_learned_conditioning_anima(self, model, original_get_learned_conditioning):
    text_processing_engine = getattr(model, "text_processing_engine_qwen", None)
    if text_processing_engine is None:
        text_processing_engine = model.text_processing_engine_anima

    def get_learned_conditioning(prompt):
        conds = original_get_learned_conditioning(prompt)
        if not self.active or not isinstance(conds, list):
            return conds

        prompt_lines = list(prompt)
        if len(prompt_lines) != len(conds):
            return conds

        crossattn = []
        negpip_mask = []
        for line, cond in zip(prompt_lines, conds):
            if not isinstance(cond, torch.Tensor):
                return conds

            cond_data = cond.reshape(-1, cond.shape[-1]) if cond.ndim > 2 else cond
            if cond_data.ndim != 2:
                return conds

            mask = build_anima_negpip_mask(text_processing_engine, line, cond_data.shape[0], cond_data.device, cond_data.dtype)
            crossattn.append(cond_data * mask.unsqueeze(-1).to(cond_data))
            negpip_mask.append(mask.unsqueeze(-1).to(cond_data))

        return {
            COND_KEY_C: torch.stack(crossattn, dim=0),
            "c_negpip_mask": torch.stack(negpip_mask, dim=0),
        }

    get_learned_conditioning._negpip_anima_hook = True
    get_learned_conditioning._negpip_original = original_get_learned_conditioning
    return get_learned_conditioning

def hook_compile_conditions_anima(condition_module, original_compile_conditions):
    def compile_conditions(cond):
        if cond is None:
            return None

        if isinstance(cond, dict) and COND_KEY_C in cond and COND_KEY_V not in cond:
            cross_attn = cond[COND_KEY_C]
            model_conds = {"c_crossattn": condition_module.ConditionCrossAttn(cross_attn)}
            if "c_negpip_mask" in cond:
                model_conds["c_negpip_mask"] = condition_module.Condition(cond["c_negpip_mask"])
            return [dict(cross_attn=cross_attn, model_conds=model_conds)]

        return original_compile_conditions(cond)

    compile_conditions._negpip_anima_hook = True
    compile_conditions._negpip_original = original_compile_conditions
    return compile_conditions

def hook_forward_anima_model(self, module, original_forward):
    def forward(*args, **kwargs):
        context = kwargs.get("context", None)
        if context is None and len(args) >= 3:
            context = args[2]

        transformer_options = kwargs.get("transformer_options", {})
        transformer_options = dict(transformer_options) if transformer_options is not None else {}

        negpip_mask = kwargs.get("c_negpip_mask", None)
        if negpip_mask is None and context is not None:
            negpip_mask = torch.ones(context.shape[0], context.shape[1], 1, device=context.device, dtype=context.dtype)

        if negpip_mask is not None:
            transformer_options["negpip_mask"] = negpip_mask
            kwargs["transformer_options"] = transformer_options

        return original_forward(*args, **kwargs)

    forward._negpip_anima_hook = True
    forward._negpip_original = original_forward
    return forward

def fit_anima_negpip_mask(mask: torch.Tensor, batch_size: int, token_length: int, device, dtype):
    if mask is None or not torch.is_tensor(mask):
        return None

    mask = mask.to(device=device, dtype=dtype)
    while mask.ndim > 3 and mask.shape[1] == 1:
        mask = mask.squeeze(1)

    if mask.ndim == 1:
        mask = mask.view(1, -1, 1)
    elif mask.ndim == 2:
        mask = mask.unsqueeze(0)

    if mask.ndim != 3:
        return None

    if mask.shape[-1] != 1:
        mask = mask[..., :1]

    if mask.shape[-2] != token_length:
        if token_length % mask.shape[-2] == 0:
            mask = mask.repeat(1, token_length // mask.shape[-2], 1)
        elif mask.shape[-2] > token_length:
            mask = mask[:, :token_length, :]
        else:
            mask = F.pad(mask, (0, 0, 0, token_length - mask.shape[-2]), value=1.0)

    if mask.shape[0] == batch_size:
        return mask

    if mask.shape[0] == 1:
        return mask.expand(batch_size, -1, -1)

    repeats = (batch_size + mask.shape[0] - 1) // mask.shape[0]
    return mask.repeat(repeats, 1, 1)[:batch_size]

def remember_forge_couple_negpip_masks(kwargs: dict):
    num_conds = len(kwargs) // 2 + 1
    masks = []

    for i in range(1, num_conds):
        cond = kwargs.get(f"cond_{i}")
        if isinstance(cond, dict) and "c_negpip_mask" in cond:
            mask = cond["c_negpip_mask"]
            if torch.is_tensor(mask):
                masks.append(mask[0] if mask.ndim >= 3 else mask)
                continue
        masks.append(None)

    if any(mask is not None for mask in masks):
        ANIMA_HOOK_STATE["forge_couple_negpip_masks"] = masks
    else:
        ANIMA_HOOK_STATE.pop("forge_couple_negpip_masks", None)

def normalize_forge_couple_anima_kwargs(kwargs: dict):
    if not isinstance(kwargs, dict):
        return kwargs

    normalized = None
    num_conds = len(kwargs) // 2 + 1

    for i in range(1, num_conds):
        cond_key = f"cond_{i}"
        cond = kwargs.get(cond_key)
        if not isinstance(cond, dict) or COND_KEY_C not in cond:
            continue

        crossattn = cond[COND_KEY_C]
        if not torch.is_tensor(crossattn):
            continue

        if normalized is None:
            normalized = dict(kwargs)

        # Forge Couple v7.0.7 expects Anima conds to support cond[0][0].
        # Keep the NegPiP mask in our side-channel, but pass native-like conds.
        normalized[cond_key] = [crossattn]

    return normalized if normalized is not None else kwargs

def patch_forge_couple_anima_compat():
    try:
        from lib_couple.anima import AttentionCoupleAnima
    except Exception:
        return

    current_patch = AttentionCoupleAnima.patch_dit
    if getattr(current_patch, "_negpip_compat", False):
        return

    @wraps(current_patch)
    def patch_dit(model, base_mask, width: int, height: int, kwargs: dict):
        remember_forge_couple_negpip_masks(kwargs)
        return current_patch(model, base_mask, width, height, normalize_forge_couple_anima_kwargs(kwargs))

    patch_dit._negpip_compat = True
    patch_dit._negpip_original = current_patch
    AttentionCoupleAnima.patch_dit = staticmethod(patch_dit)

def align_anima_negpip_mask(negpip_mask: torch.Tensor, context: torch.Tensor, transformer_options: dict | None):
    if negpip_mask is None or context is None:
        return None

    while negpip_mask.ndim > context.ndim and negpip_mask.shape[1] == 1:
        negpip_mask = negpip_mask.squeeze(1)

    if negpip_mask.ndim == context.ndim - 1:
        negpip_mask = negpip_mask.unsqueeze(-1)

    if negpip_mask.ndim != context.ndim:
        return None

    if negpip_mask.shape[-2] != context.shape[-2]:
        if context.shape[-2] % negpip_mask.shape[-2] == 0:
            negpip_mask = negpip_mask.repeat(1, context.shape[-2] // negpip_mask.shape[-2], 1)
        elif negpip_mask.shape[-2] > context.shape[-2]:
            negpip_mask = negpip_mask[:, : context.shape[-2], :]
        else:
            negpip_mask = F.pad(negpip_mask, (0, 0, 0, context.shape[-2] - negpip_mask.shape[-2]), value=1.0)

    if negpip_mask.shape[0] == context.shape[0]:
        return negpip_mask

    cond_or_unconds = transformer_options.get("cond_or_uncond", None) if transformer_options else None
    if cond_or_unconds:
        chunk_count = len(cond_or_unconds)
        if negpip_mask.shape[0] % chunk_count == 0:
            batch_size = negpip_mask.shape[0] // chunk_count
            cond_chunks = sum(1 for x in cond_or_unconds if x != 1)
            uncond_chunks = chunk_count - cond_chunks
            if batch_size > 0 and cond_chunks > 0:
                expanded_chunks = context.shape[0] // batch_size
                num_conds = (expanded_chunks - uncond_chunks) // cond_chunks
                if num_conds > 0 and (uncond_chunks + cond_chunks * num_conds) * batch_size == context.shape[0]:
                    chunks = negpip_mask.chunk(chunk_count, dim=0)
                    region_masks = ANIMA_HOOK_STATE.get("forge_couple_negpip_masks") or []
                    fitted_region_masks = []
                    if num_conds > 1 and len(region_masks) >= num_conds - 1:
                        for mask in region_masks[: num_conds - 1]:
                            fitted_mask = fit_anima_negpip_mask(mask, batch_size, negpip_mask.shape[-2], negpip_mask.device, negpip_mask.dtype)
                            if fitted_mask is None:
                                fitted_region_masks = []
                                break
                            fitted_region_masks.append(fitted_mask)

                    expanded = []
                    for chunk, cond_or_uncond in zip(chunks, cond_or_unconds):
                        expanded.append(chunk)
                        if cond_or_uncond != 1 and num_conds > 1:
                            if len(fitted_region_masks) == num_conds - 1:
                                expanded.extend(fitted_region_masks)
                            else:
                                expanded.append(torch.ones(
                                    (batch_size * (num_conds - 1), negpip_mask.shape[-2], negpip_mask.shape[-1]),
                                    device=negpip_mask.device,
                                    dtype=negpip_mask.dtype,
                                ))
                    return torch.cat(expanded, dim=0)

    if context.shape[0] > negpip_mask.shape[0]:
        extra = torch.ones(
            (context.shape[0] - negpip_mask.shape[0], negpip_mask.shape[-2], negpip_mask.shape[-1]),
            device=negpip_mask.device,
            dtype=negpip_mask.dtype,
        )
        return torch.cat([negpip_mask, extra], dim=0)

    return negpip_mask[: context.shape[0]]

def restore_anima_attention_hook(attention_class, original_forward):
    current_forward = attention_class.forward
    if getattr(current_forward, "_negpip_anima_attention_hook", False):
        attention_class.forward = original_forward or getattr(current_forward, "_negpip_original", current_forward)
        return

    if getattr(current_forward, "_couple", False) and hasattr(attention_class, "couple_orig_forward"):
        couple_original = attention_class.couple_orig_forward
        if getattr(couple_original, "_negpip_anima_attention_hook", False):
            attention_class.couple_orig_forward = original_forward or getattr(couple_original, "_negpip_original", couple_original)

def hook_forward_a(self, original_forward):
    def forward(module, x: torch.Tensor, context: torch.Tensor | None = None, rope_emb: torch.Tensor | None = None, transformer_options: dict | None = {}):
        negpip_mask = transformer_options.get("negpip_mask") if transformer_options else None
        is_self_attn = getattr(module, "is_selfattn", getattr(module, "is_SelfAttn", False))

        if context is None or negpip_mask is None or is_self_attn:
            return original_forward(module, x, context=context, rope_emb=rope_emb, transformer_options=transformer_options)

        negpip_mask = align_anima_negpip_mask(negpip_mask, context, transformer_options)
        if negpip_mask is None:
            return original_forward(module, x, context=context, rope_emb=rope_emb, transformer_options=transformer_options)

        q = module.q_proj(x)
        context_k = context
        context_v = context_k
        context_v = context_v * negpip_mask.to(context_v)

        k = module.k_proj(context_k)
        v = module.v_proj(context_v)

        q, k, v = map(
            lambda t: rearrange(t, "b ... (h d) -> b ... h d", h=module.n_heads, d=module.head_dim),
            (q, k, v),
        )

        q = module.q_norm(q)
        k = module.k_norm(k)
        v = module.v_norm(v)

        return module.compute_attention(q, k, v, transformer_options=transformer_options)

    forward._negpip_anima_attention_hook = True
    forward._negpip_original = original_forward
    return forward

def setup_anima_hooks(self, p):
    import backend.sampling.condition as condition_module
    import backend.sampling.sampling_function as sampling_function_module
    patch_forge_couple_anima_compat()

    root_module = p.sd_model.forge_objects.unet.model
    diffusion_model = p.sd_model.forge_objects.unet.model.diffusion_model

    if ANIMA_HOOK_STATE.get("patched", False):
        if ANIMA_HOOK_STATE.get("model") is p.sd_model and ANIMA_HOOK_STATE.get("diffusion_model") is diffusion_model:
            condition_module.compile_conditions = ANIMA_HOOK_STATE["compile_conditions"]
            sampling_function_module.compile_conditions = ANIMA_HOOK_STATE["compile_conditions"]
            self.anima_patched = True
            return
        restore_anima_hooks(self, p)

    self.anima_model = p.sd_model
    self.anima_diffusion_model = diffusion_model
    self.anima_condition_module = condition_module
    self.anima_sampling_function_module = sampling_function_module

    self.anima_orig_get_learned_conditioning = getattr(p.sd_model.get_learned_conditioning, "_negpip_original", p.sd_model.get_learned_conditioning)
    self.anima_orig_forward = getattr(diffusion_model.forward, "_negpip_original", diffusion_model.forward)
    self.anima_orig_compile_conditions = getattr(condition_module.compile_conditions, "_negpip_original", condition_module.compile_conditions)
    self.anima_orig_sampling_compile_conditions = getattr(sampling_function_module.compile_conditions, "_negpip_original", sampling_function_module.compile_conditions)

    p.sd_model.get_learned_conditioning = hook_get_learned_conditioning_anima(self, p.sd_model, self.anima_orig_get_learned_conditioning)
    diffusion_model.forward = hook_forward_anima_model(self, diffusion_model, self.anima_orig_forward)

    compile_conditions = hook_compile_conditions_anima(condition_module, self.anima_orig_compile_conditions)
    condition_module.compile_conditions = compile_conditions
    sampling_function_module.compile_conditions = compile_conditions

    self.handle = hook_forwards_a(self, root_module)
    self.anima_patched = True
    ANIMA_HOOK_STATE.clear()
    ANIMA_HOOK_STATE.update({
        "patched": True,
        "model": p.sd_model,
        "root_module": root_module,
        "diffusion_model": diffusion_model,
        "condition_module": condition_module,
        "sampling_function_module": sampling_function_module,
        "orig_get_learned_conditioning": self.anima_orig_get_learned_conditioning,
        "orig_forward": self.anima_orig_forward,
        "orig_compile_conditions": self.anima_orig_compile_conditions,
        "orig_sampling_compile_conditions": self.anima_orig_sampling_compile_conditions,
        "attention_class": getattr(self, "anima_attention_class", None),
        "orig_attention_forward": getattr(self, "anima_orig_attention_forward", None),
        "compile_conditions": compile_conditions,
    })

def restore_anima_hooks(self, p):
    if not (getattr(self, "anima_patched", False) or ANIMA_HOOK_STATE.get("patched", False)):
        return

    state = ANIMA_HOOK_STATE
    anima_model = state.get("model", getattr(self, "anima_model", None))
    diffusion_model = state.get("diffusion_model", getattr(self, "anima_diffusion_model", None))
    condition_module = state.get("condition_module", getattr(self, "anima_condition_module", None))
    sampling_function_module = state.get("sampling_function_module", getattr(self, "anima_sampling_function_module", None))
    root_module = state.get("root_module", None)

    if anima_model is not None:
        current = getattr(anima_model, "get_learned_conditioning", None)
        if getattr(current, "_negpip_anima_hook", False):
            anima_model.get_learned_conditioning = state.get("orig_get_learned_conditioning", getattr(self, "anima_orig_get_learned_conditioning", current))

    if diffusion_model is not None:
        current = getattr(diffusion_model, "forward", None)
        if getattr(current, "_negpip_anima_hook", False):
            diffusion_model.forward = state.get("orig_forward", getattr(self, "anima_orig_forward", current))

    if condition_module is not None:
        current = getattr(condition_module, "compile_conditions", None)
        if getattr(current, "_negpip_anima_hook", False):
            condition_module.compile_conditions = state.get("orig_compile_conditions", getattr(self, "anima_orig_compile_conditions", current))

    if sampling_function_module is not None:
        current = getattr(sampling_function_module, "compile_conditions", None)
        if getattr(current, "_negpip_anima_hook", False):
            sampling_function_module.compile_conditions = state.get("orig_sampling_compile_conditions", getattr(self, "anima_orig_sampling_compile_conditions", current))

    if root_module is not None:
        hook_forwards_a(self, root_module, remove=True)

    self.anima_patched = False
    ANIMA_HOOK_STATE.clear()
    ANIMA_HOOK_STATE["patched"] = False

class InputAccordionImpl(gr.Checkbox):
    webui_do_not_create_gradio_pyi_thank_you = True
    global_index = 2244096 + 2 #NegPiP

    @wraps(gr.Checkbox.__init__)
    def __init__(self, value=None, setup=False, **kwargs):
        if not setup:
            super().__init__(value=value, **kwargs)
            return

        self.accordion_id = kwargs.get('elem_id')
        if self.accordion_id is None:
            self.accordion_id = f"input-accordion-m-{InputAccordionImpl.global_index}"
            InputAccordionImpl.global_index += 1

        kwargs_checkbox = {
            **kwargs,
            "elem_id": f"{self.accordion_id}-checkbox",
            "visible": False,
        }
        super().__init__(value=value, **kwargs_checkbox)
        self.change(fn=None, _js='function(checked){ inputAccordionChecked("' + self.accordion_id + '", checked); }', inputs=[self])

        kwargs_accordion = {
            **kwargs,
            "elem_id": self.accordion_id,
            "label": kwargs.get('label', 'Accordion'),
            "elem_classes": ['input-accordion-m'],
            "open": False,
        }

        self.accordion = gr.Accordion(**kwargs_accordion)

    def extra(self):
        return gr.Column(elem_id=self.accordion_id + '-extra', elem_classes='input-accordion-extra', min_width=0)

    def __enter__(self):
        self.accordion.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.accordion.__exit__(exc_type, exc_val, exc_tb)

    def get_block_name(self):
        return "checkbox"

def InputAccordion(value=None, **kwargs):
    return InputAccordionImpl(value=value, setup=True, **kwargs)

# Check for Gradio version 4; see Forge architecture rework
IS_GRADIO_4 = version.parse(gr.__version__) >= version.parse("4.0.0")
# check if Forge or auto1111 pure; extremely hacky

# Forge patches

# See discussion at, class versus instance __module__
# https://github.com/LEv145/--sd-webui-ar-plus/issues/24
# Hack for Forge with Gradio 4.0; see `get_component_class_id` in `venv/lib/site-packages/gradio/components/base.py`
if IS_GRADIO_4:
    InputAccordionImpl.__module__ = "modules.ui_components"
