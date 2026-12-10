import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import {
  api,
  type AuxInferenceSettings,
  type AuxSelection,
  type AuxSettingsView,
} from "../../shared/api";
import { PageContent } from "../../shell/layout/PageContent";
import { Button } from "../../shared/ui/Button";
import { Switch } from "../../shared/ui/Switch";
import { Tabs, type TabItem } from "../../shared/ui/Tabs";
import { TitledCard } from "../../shared/ui/TitledCard";
import { useMessage } from "../../shared/ui/message";
import { useAppStore } from "../../shared/store/appStore";
import {
  AuxPolicyEditor,
  normalizeAuxSelection,
  selectionSummary,
  validateAuxDraft,
} from "./AuxPolicyEditor";
import { AuxPrivacyCard } from "./AuxPrivacyCard";
import styles from "./AuxSettingsCard.module.scss";

type OverrideKey = "summarization" | "thinking_notes" | "prompt_cache_refill" | "prompt_suggestion";

const overrideItems: Array<{ key: OverrideKey; title: string; hint: string }> = [
  {
    key: "summarization",
    title: t("上下文压缩摘要"),
    hint: t("流内 InvokeModel 的上下文摘要，或标记为摘要动作的运行。"),
  },
  {
    key: "thinking_notes",
    title: t("思考笔记"),
    hint: t("为思考过程生成展示用短标题，属装饰性输出。"),
  },
  {
    key: "prompt_cache_refill",
    title: t("提示词缓存保活"),
    hint: t("对话空闲时的缓存保活调用；多数第三方上游可关闭以省钱。"),
  },
  {
    key: "prompt_suggestion",
    title: t("追问建议"),
    hint: t("回合结束后的输入框建议；新路径本地环会话下通常不可见。"),
  },
];

function cloneSettings(settings: AuxInferenceSettings): AuxInferenceSettings {
  return {
    ...settings,
    unified: { ...settings.unified },
    summarization: settings.summarization ? { ...settings.summarization } : null,
    thinking_notes: settings.thinking_notes ? { ...settings.thinking_notes } : null,
    prompt_cache_refill: settings.prompt_cache_refill ? { ...settings.prompt_cache_refill } : null,
    prompt_suggestion: settings.prompt_suggestion ? { ...settings.prompt_suggestion } : null,
  };
}

function preparePayload(draft: AuxInferenceSettings): AuxInferenceSettings {
  const normalizeOptional = (value: AuxSelection | null) => (value ? normalizeAuxSelection(value) : null);
  const normalizeSummarization = (value: AuxSelection | null) => {
    const normalized = normalizeOptional(value);
    if (!normalized || normalized.kind !== "none") return normalized;
    return { kind: "current" as const, model_id: "" };
  };
  return {
    unified: normalizeAuxSelection(draft.unified),
    summarization: normalizeSummarization(draft.summarization),
    thinking_notes: normalizeOptional(draft.thinking_notes),
    prompt_cache_refill: normalizeOptional(draft.prompt_cache_refill),
    prompt_suggestion: normalizeOptional(draft.prompt_suggestion),
    intercept_local_telemetry: draft.intercept_local_telemetry,
  };
}

export function AuxSettingsPage() {
  const message = useMessage();
  const { models, plugins } = useAppStore();
  const [view, setView] = useState<AuxSettingsView | null>(null);
  const [generalDraft, setGeneralDraft] = useState<AuxInferenceSettings | null>(null);
  const [itemsDraft, setItemsDraft] = useState<AuxInferenceSettings | null>(null);
  const [editingGeneral, setEditingGeneral] = useState(false);
  const [editingItems, setEditingItems] = useState(false);
  const [savingGeneral, setSavingGeneral] = useState(false);
  const [savingItems, setSavingItems] = useState(false);

  useEffect(() => {
    void api.auxSettings().then((loaded) => {
      setView(loaded);
      setGeneralDraft(cloneSettings(loaded.settings));
      setItemsDraft(cloneSettings(loaded.settings));
    }).catch((cause: unknown) => message(cause instanceof Error ? cause.message : String(cause)));
  }, [message]);

  const modelLabel = useCallback((id: string) => {
    const builtin = models.find((model) => model.model_hash === id);
    if (builtin) {
      return builtin.display_name && builtin.display_name !== builtin.model_id
        ? `${builtin.display_name}（${builtin.model_id}）`
        : builtin.display_name || builtin.model_id;
    }
    for (const plugin of plugins) {
      for (const provider of plugin.providers) {
        const model = provider.models.find((entry) => entry.id === id);
        if (model) return model.displayName;
      }
    }
    return id;
  }, [models, plugins]);

  const persist = useCallback(async (next: AuxInferenceSettings) => {
    const validation = validateAuxDraft(next, view?.supports_cursor ?? false);
    if (validation) throw new Error(validation);
    const saved = await api.setAuxSettings(preparePayload(next));
    setView(saved);
    const cloned = cloneSettings(saved.settings);
    setGeneralDraft(cloned);
    setItemsDraft(cloned);
    return saved;
  }, [view?.supports_cursor]);

  const saveGeneral = async () => {
    if (!view || !generalDraft) return;
    try {
      setSavingGeneral(true);
      await persist({
        ...view.settings,
        unified: generalDraft.unified,
        intercept_local_telemetry: generalDraft.intercept_local_telemetry,
      });
      setEditingGeneral(false);
      message(t("辅助能力设置已保存"));
    } catch (cause) {
      message(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setSavingGeneral(false);
    }
  };

  const saveItems = async () => {
    if (!view || !itemsDraft) return;
    try {
      setSavingItems(true);
      await persist({
        ...view.settings,
        summarization: itemsDraft.summarization,
        thinking_notes: itemsDraft.thinking_notes,
        prompt_cache_refill: itemsDraft.prompt_cache_refill,
        prompt_suggestion: itemsDraft.prompt_suggestion,
      });
      setEditingItems(false);
      message(t("辅助能力设置已保存"));
    } catch (cause) {
      message(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setSavingItems(false);
    }
  };

  const cancelGeneral = () => {
    if (view) setGeneralDraft(cloneSettings(view.settings));
    setEditingGeneral(false);
  };

  const cancelItems = () => {
    if (view) setItemsDraft(cloneSettings(view.settings));
    setEditingItems(false);
  };

  const officialModels = view?.official_models ?? [];
  const supportsCursor = view?.supports_cursor ?? false;
  const savedSettings = view?.settings;
  const unifiedForDisplay = savedSettings?.unified ?? { kind: "current" as const, model_id: "" };

  const generalAction = editingGeneral ? (
    <div className={styles.actionGroup}>
      <Button size="small" disabled={savingGeneral} onClick={cancelGeneral}>{t("取消")}</Button>
      <Button variant="primary" size="small" disabled={savingGeneral || !generalDraft} onClick={() => void saveGeneral()}>
        {savingGeneral ? t("保存中…") : t("保存")}
      </Button>
    </div>
  ) : (
    <button type="button" className={styles.textButton} disabled={!view} onClick={() => setEditingGeneral(true)}>
      {t("编辑")}
    </button>
  );

  const itemsAction = editingItems ? (
    <div className={styles.actionGroup}>
      <Button size="small" disabled={savingItems} onClick={cancelItems}>{t("取消")}</Button>
      <Button variant="primary" size="small" disabled={savingItems || !itemsDraft} onClick={() => void saveItems()}>
        {savingItems ? t("保存中…") : t("保存")}
      </Button>
    </div>
  ) : (
    <button type="button" className={styles.textButton} disabled={!view} onClick={() => setEditingItems(true)}>
      {t("编辑")}
    </button>
  );

  const tabs: TabItem[] = useMemo(() => [
    {
      value: "general",
      label: t("通用"),
      content: (
        <div className={styles.tabPanel}>
          <TitledCard title={t("统一策略")} action={generalAction}>
            <div className={styles.cardBody}>
              <div className={styles.row}>
                <div className={styles.description}>
                  <strong>{t("默认辅助推理策略")}</strong>
                  <small>{t("未单独配置的辅助项将继承此策略。")}</small>
                </div>
                {editingGeneral && generalDraft ? (
                  <AuxPolicyEditor
                    value={generalDraft.unified}
                    unified={generalDraft.unified}
                    officialModels={officialModels}
                    supportsCursor={supportsCursor}
                    disabled={savingGeneral}
                    onChange={(unified) => unified && setGeneralDraft({ ...generalDraft, unified })}
                  />
                ) : (
                  <span className={styles.value}>
                    {savedSettings
                      ? selectionSummary(savedSettings.unified, unifiedForDisplay, modelLabel)
                      : t("加载中…")}
                  </span>
                )}
              </div>
            </div>
          </TitledCard>
          <TitledCard title={t("本地遥测接管")}>
            <div className={styles.cardBody}>
              <div className={styles.row}>
                <div className={styles.description}>
                  <strong>{t("拦截本地模型遥测")}</strong>
                  <small>{t("对命中本地 BYOK 模型名的回合末遥测请求返回空响应，减少官方侧模型名校验错误。")}</small>
                </div>
                <Switch
                  label={t("拦截本地模型遥测")}
                  checked={editingGeneral ? (generalDraft?.intercept_local_telemetry ?? false) : (savedSettings?.intercept_local_telemetry ?? false)}
                  disabled={!view || (!editingGeneral && !generalDraft) || savingGeneral}
                  onChange={(intercept_local_telemetry) => {
                    if (!generalDraft) return;
                    setGeneralDraft({ ...generalDraft, intercept_local_telemetry });
                    if (!editingGeneral) setEditingGeneral(true);
                  }}
                />
              </div>
            </div>
          </TitledCard>
        </div>
      ),
    },
    {
      value: "items",
      label: t("单项"),
      content: (
        <div className={styles.tabPanel}>
          <ItemsTabHeader itemsAction={itemsAction} />
          {overrideItems.map((item) => (
            <TitledCard key={item.key} title={item.title}>
              <div className={styles.cardBody}>
                <div className={styles.row}>
                  <div className={styles.description}>
                    <strong>{item.title}</strong>
                    <small>{item.hint}</small>
                  </div>
                  {editingItems && itemsDraft ? (
                    <AuxPolicyEditor
                      value={itemsDraft[item.key]}
                      unified={itemsDraft.unified}
                      allowInherit
                      hideNoneOption={item.key === "summarization"}
                      officialModels={officialModels}
                      supportsCursor={supportsCursor}
                      disabled={savingItems}
                      onChange={(selection) => setItemsDraft({ ...itemsDraft, [item.key]: selection })}
                    />
                  ) : (
                    <span className={styles.value}>
                      {savedSettings
                        ? selectionSummary(savedSettings[item.key], savedSettings.unified, modelLabel)
                        : t("加载中…")}
                    </span>
                  )}
                </div>
              </div>
            </TitledCard>
          ))}
        </div>
      ),
    },
    {
      value: "about",
      label: t("说明"),
      content: <AuxPrivacyCard />,
    },
  ], [
    editingGeneral,
    editingItems,
    generalAction,
    generalDraft,
    itemsAction,
    itemsDraft,
    modelLabel,
    officialModels,
    savedSettings,
    savingGeneral,
    savingItems,
    supportsCursor,
    unifiedForDisplay,
    view,
  ]);

  return (
    <PageContent
      title={t("辅助能力")}
      sections={[{ key: "aux-settings", estimatedHeight: 1400, content: <div className={styles.page}><Tabs items={tabs} defaultValue="general" /></div> }]}
    />
  );
}

function ItemsTabHeader({ itemsAction }: { itemsAction: ReactNode }) {
  return (
    <div className={styles.itemsHeader}>
      <p className={styles.itemsLead}>{t("可为每一项单独覆盖统一策略；选择「跟随统一策略」表示不单独设置。")}</p>
      <div className={styles.itemsHeaderAction}>{itemsAction}</div>
    </div>
  );
}