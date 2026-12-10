import { TitledCard } from "../../shared/ui/TitledCard";
import styles from "./AuxSettingsCard.module.scss";

type PrivacyItem = {
  title: string;
  purpose: string;
  privacy: string;
  cost: string;
  whenOff: string;
};

const items: PrivacyItem[] = [
  {
    title: t("上下文压缩摘要"),
    purpose: t("在对话变长时，用较小模型或指定模型对历史上下文做摘要，以便继续在同一会话中推理。"),
    privacy: t("摘要输入来自当前会话消息；走 BYOK 时数据发往你所选上游，走官方模型时发往 Cursor 官方推理服务。"),
    cost: t("每次触发压缩可能额外消耗 Token；「指定官方模型」会计入官方账号额度。"),
    whenOff: t("客户端不再收到可宣告的摘要能力，长对话可能仅依赖本地截断，更容易触达上下文上限。"),
  },
  {
    title: t("思考笔记"),
    purpose: t("为推理过程生成简短标题式「思考笔记」，主要用于界面展示，不参与主回答内容。"),
    privacy: t("输入为当前回合相关上下文；BYOK 发往自建上游，官方模型发往 Cursor。"),
    cost: t("体量通常较小，但仍是一次额外模型调用；官方档按官方计费。"),
    whenOff: t("思考笔记区域为空，不影响主回答是否正常返回。"),
  },
  {
    title: t("提示词缓存保活"),
    purpose: t("在对话空闲时发送保活请求，尝试维持上游提示词缓存（若上游支持）。"),
    privacy: t("可能携带会话片段；第三方上游未必理解该语义，多数情况下仅相当于额外请求。"),
    cost: t("空闲时可能周期性产生调用与 Token；默认建议关闭以节省费用。"),
    whenOff: t("保活请求被静默忽略，不影响正常对话。"),
  },
  {
    title: t("追问建议"),
    purpose: t("在回合结束后，根据最近对话生成输入框灰色追问建议（仅老路径 RunSSE 可见）。"),
    privacy: t("使用会话尾部消息拼 prompt；BYOK 在本地记录，官方档额外一次官方推理。"),
    cost: t("每回合最多一次短输出调用；官方档消耗官方额度。"),
    whenOff: t("不再出现灰色建议，无额外调用。"),
  },
  {
    title: t("本地遥测接管"),
    purpose: t("拦截命中本地 BYOK 模型名的回合末遥测 RPC，避免官方接口返回模型名错误。"),
    privacy: t("本地 Token 下请求体可不解析即丢弃；官方 Token 下仅读取模型名字段用于判别，其余字段仍可能转发。"),
    cost: t("通常无模型费用；官方 Token 下可能多一次小包转发。"),
    whenOff: t("遥测请求按原路径转发，本地模型名可能导致官方侧报错日志。"),
  },
];

export function AuxPrivacyCard() {
  return (
    <div className={styles.privacyList}>
      {items.map((item) => (
        <TitledCard key={item.title} title={item.title}>
          <dl className={styles.privacyBody}>
            <PrivacyEntry label={t("用途")} value={item.purpose} />
            <PrivacyEntry label={t("隐私与数据去向")} value={item.privacy} />
            <PrivacyEntry label={t("开销与账号")} value={item.cost} />
            <PrivacyEntry label={t("关闭后")} value={item.whenOff} />
          </dl>
        </TitledCard>
      ))}
    </div>
  );
}

function PrivacyEntry({ label, value }: { label: string; value: string }) {
  return (
    <div className={styles.privacyRow}>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}