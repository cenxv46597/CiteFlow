import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react';
import { ApiError, createWorkspace, createKnowledgeBase, isResourceOffset, RESOURCE_CREATE_UNCONFIRMED,
  listDocuments, isAnswerTopK, isDocumentOffset, isDocumentStatusFilter, isSearchStrategy, normalizeDocumentFilenameQuery,
  listKnowledgeBases, listWorkspaces, login, logout, restoreSession,
  uploadDocument, UploadUnconfirmedError, UPLOAD_UNCONFIRMED_MESSAGE,
  getDocument, listDocumentChunks, createDocumentChunks, ChunkUnconfirmedError, CHUNK_UNCONFIRMED_MESSAGE,
  createDocumentEmbeddings, EmbeddingUnconfirmedError, EMBEDDING_UNCONFIRMED_MESSAGE,
  searchKnowledgeBase, SearchUnconfirmedError, SEARCH_UNCONFIRMED_MESSAGE,
  answerKnowledgeBase, AnswerUnconfirmedError, ANSWER_UNCONFIRMED_MESSAGE,
  type AnswerTopK, type DocumentChunk, type DocumentStatusFilter, type KnowledgeBase, type KnowledgeDocument, type SearchStrategy, type Session, type Workspace } from './api';
import DocumentList from './DocumentList';
import { DirectoryPagination, ResourceCreate } from './ResourceDirectoryControls';
import DocumentUpload, { type UploadOutcome } from './DocumentUpload';
import DocumentProcessing, { type ChunkOutcome } from './DocumentProcessing';
import DocumentEmbedding, { type EmbeddingOutcome } from './DocumentEmbedding';
import KnowledgeSearch, { type SearchOutcome } from './KnowledgeSearch';
import KnowledgeAnswer, { type AnswerOutcome } from './KnowledgeAnswer';
import { readAnswerCitationSource, AnswerCitationSourceError } from './answer-source-api';
import { downloadAnswerText } from './answer-export';
import KnowledgeConversation, { type ConversationView } from './KnowledgeConversation';
import KnowledgeWorkflow, { type WorkflowView } from './KnowledgeWorkflow';
import WorkflowHistory, { type WorkflowHistoryView } from './WorkflowHistory';
import { isWorkflowHistoryOffset, isWorkflowHistoryStatusFilter, listAnswerWorkflows,
  type WorkflowHistoryItem, type WorkflowHistoryStatusFilter } from './workflow-history-api';
import { createAnswerWorkflow, executeAnswerWorkflow, readAnswerWorkflow, WorkflowUnconfirmedError,
  resumeAnswerWorkflow, canResumeWorkflow, sameWorkflowMeta, canReadSavedWorkflowAnswer, readSavedWorkflowAnswer,
  WORKFLOW_NOTICES, type WorkflowCreation, type WorkflowExecution, type WorkflowResume } from './workflow-api';
import {
  createConversation, sendFirstConversationMessage, getConversationSnapshot, ConversationUnconfirmedError,
  CONVERSATION_CREATE_UNCONFIRMED_MESSAGE, CONVERSATION_MESSAGE_UNCONFIRMED_MESSAGE,
  type FirstMessageRequest,
  submitConversationCondition, CONDITION_UNCONFIRMED_MESSAGE, type ConditionRequest,
  executeConversationBilling, BILLING_UNCONFIRMED_MESSAGE, type BillingExecutionRequest,
} from './conversation-api';

type Busy = 'restore' | 'login' | 'workspaces' | 'knowledge-bases' | 'resource-create' | 'documents' | 'upload'
  | 'document-detail' | 'chunking' | 'embedding' | 'search' | 'answer' | 'answer-source'
  | 'conversation-create' | 'conversation-message' | 'conversation-supplement' | 'conversation-execute'
  | 'conversation-read' | 'workflow-create' | 'workflow-execute' | 'workflow-resume' | 'workflow-read'
  | 'workflow-answer-read' | 'workflow-history-list' | 'workflow-history-read' | 'workflow-history-answer' | 'logout' | null;
type Phase = 'restoring' | 'restore-error' | 'login' | 'workspace';

export default function App() {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [session, setSession] = useState<Session | null>(null);
  const [phase, setPhase] = useState<Phase>('restoring');
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [workspaceOffset, setWorkspaceOffset] = useState(0);
  const [knowledgeBaseOffset, setKnowledgeBaseOffset] = useState(0);
  const [resourceNotice, setResourceNotice] = useState('');
  const [selectedWorkspace, setSelectedWorkspace] = useState<Workspace | null>(null);
  const [knowledgeBases, setKnowledgeBases] = useState<KnowledgeBase[]>([]);
  const [selectedKnowledgeBase, setSelectedKnowledgeBase] = useState<KnowledgeBase | null>(null);
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [documentOffset, setDocumentOffset] = useState(0);
  const [documentFilenameQuery, setDocumentFilenameQuery] = useState('');
  const [documentFilenameDraft, setDocumentFilenameDraft] = useState('');
  const [documentStatusFilter, setDocumentStatusFilter] = useState<DocumentStatusFilter>('all');
  const [documentStatusDraft, setDocumentStatusDraft] = useState<DocumentStatusFilter>('all');
  const [uploadOutcome, setUploadOutcome] = useState<UploadOutcome | null>(null);
  const [selectedDocument, setSelectedDocument] = useState<KnowledgeDocument | null>(null);
  const [documentDetail, setDocumentDetail] = useState<KnowledgeDocument | null>(null);
  const [chunks, setChunks] = useState<DocumentChunk[] | null>(null);
  const [chunkOutcome, setChunkOutcome] = useState<ChunkOutcome | null>(null);
  const [embeddingOutcome, setEmbeddingOutcome] = useState<EmbeddingOutcome | null>(null);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchOutcome, setSearchOutcome] = useState<SearchOutcome | null>(null);
  const [answerOpen, setAnswerOpen] = useState(false);
  const [answerOutcome, setAnswerOutcome] = useState<AnswerOutcome | null>(null);
  const [conversationView, setConversationView] = useState<ConversationView | null>(null);
  const [workflowView, setWorkflowView] = useState<WorkflowView | null>(null);
  const [workflowHistoryView, setWorkflowHistoryView] = useState<WorkflowHistoryView | null>(null);
  const [busy, setBusy] = useState<Busy>('restore');
  const [error, setError] = useState('');
  const generation = useRef(0);
  const pending = useRef<AbortController | null>(null);

  const reset = useCallback((message = '', next: Phase = 'login') => {
    generation.current += 1;
    pending.current?.abort();
    pending.current = null;
    setSession(null);
    setWorkspaceOffset(0);
    setKnowledgeBaseOffset(0);
    setResourceNotice('');
    setPhase(next);
    setWorkspaces([]);
    setSelectedWorkspace(null);
    setKnowledgeBases([]);
    setSelectedKnowledgeBase(null);
    setDocuments([]);
    setDocumentOffset(0);
    setDocumentFilenameQuery('');
    setDocumentFilenameDraft('');
    setDocumentStatusFilter('all');
    setDocumentStatusDraft('all');
    setUploadOutcome(null);
    setSelectedDocument(null);
    setDocumentDetail(null);
    setChunks(null);
    setChunkOutcome(null);
    setEmbeddingOutcome(null);
    setSearchOpen(false);
    setSearchOutcome(null);
    setAnswerOpen(false);
    setAnswerOutcome(null);
    setConversationView(null);
    setWorkflowView(null);
    setWorkflowHistoryView(null);
    setPassword('');
    setBusy(null);
    setError(message);
  }, []);

  useEffect(() => {
    void restore();
    return () => {
      generation.current += 1;
      pending.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!session) return;
    const timer = window.setTimeout(
      () => reset('登录已到期，请重新登录。'),
      Math.max(0, session.expiresAt - Date.now()),
    );
    return () => window.clearTimeout(timer);
  }, [session, reset]);

  function beginRequest() {
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    return { id: ++generation.current, controller };
  }

  function isCurrent(id: number, controller: AbortController) {
    return id === generation.current && !controller.signal.aborted;
  }

  async function refresh(offset = workspaceOffset) {
    if (!isResourceOffset(offset)) return;
    const { id, controller } = beginRequest();
    setWorkspaceOffset(offset);
    setBusy('workspaces');
    setError('');
    setWorkspaces([]);
    try {
      const rows = await listWorkspaces(controller.signal, offset);
      if (isCurrent(id, controller)) setWorkspaces(rows);
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setError(failure instanceof ApiError ? failure.message : '无法读取工作空间，请稍后重试。');
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function restore() {
    const { id, controller } = beginRequest();
    setPhase('restoring');
    setBusy('restore');
    setError('');
    setSession(null);
    setWorkspaces([]);
    setSelectedWorkspace(null);
    setKnowledgeBases([]);
    setSelectedKnowledgeBase(null);
    setDocuments([]);
    setDocumentOffset(0);
    setDocumentFilenameQuery('');
    setDocumentFilenameDraft('');
    setDocumentStatusFilter('all');
    setDocumentStatusDraft('all');
    setUploadOutcome(null);
    setSelectedDocument(null);
    setDocumentDetail(null);
    setChunks(null);
    setChunkOutcome(null);
    setEmbeddingOutcome(null);
    setSearchOpen(false);
    setSearchOutcome(null);
    setAnswerOpen(false);
    setAnswerOutcome(null);
    setConversationView(null);
    setWorkflowView(null);
    setWorkflowHistoryView(null);
    try {
      const restored = await restoreSession(controller.signal);
      if (!isCurrent(id, controller)) return;
      if (!restored) { reset(); return; }
      setSession(restored);
      setPhase('workspace');
      await refresh();
    } catch (failure) {
      if (isCurrent(id, controller)) reset(
        failure instanceof ApiError ? failure.message : '无法确认登录状态，请稍后重试。', 'restore-error',
      );
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function openWorkspace(workspace: Workspace, offset = 0) {
    if (!isResourceOffset(offset)) return;
    if (workspace.id !== selectedWorkspace?.id) setResourceNotice('');
    const { id, controller } = beginRequest();
    setKnowledgeBaseOffset(offset);
    setSelectedWorkspace(workspace);
    setKnowledgeBases([]);
    setSelectedKnowledgeBase(null);
    setDocuments([]);
    setDocumentOffset(0);
    setDocumentFilenameQuery('');
    setDocumentFilenameDraft('');
    setDocumentStatusFilter('all');
    setDocumentStatusDraft('all');
    setUploadOutcome(null);
    setSelectedDocument(null);
    setDocumentDetail(null);
    setChunks(null);
    setChunkOutcome(null);
    setEmbeddingOutcome(null);
    setSearchOpen(false);
    setSearchOutcome(null);
    setAnswerOpen(false);
    setAnswerOutcome(null);
    setConversationView(null);
    setWorkflowView(null);
    setWorkflowHistoryView(null);
    setBusy('knowledge-bases');
    setError('');
    try {
      const rows = await listKnowledgeBases(workspace.id, controller.signal, offset);
      if (isCurrent(id, controller)) setKnowledgeBases(rows);
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else if (failure instanceof ApiError && failure.status === 404) {
        setError('该工作空间不存在或你已无权访问，请返回工作空间列表。');
      } else setError(failure instanceof ApiError ? failure.message : '无法读取知识库，请稍后重试。');
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function backToWorkspaces() {
    setResourceNotice('');
    setSelectedWorkspace(null);
    setKnowledgeBases([]);
    setSelectedKnowledgeBase(null);
    setDocuments([]);
    setDocumentOffset(0);
    setDocumentFilenameQuery('');
    setDocumentFilenameDraft('');
    setDocumentStatusFilter('all');
    setDocumentStatusDraft('all');
    setUploadOutcome(null);
    setSelectedDocument(null);
    setDocumentDetail(null);
    setChunks(null);
    setChunkOutcome(null);
    setEmbeddingOutcome(null);
    setSearchOpen(false);
    setSearchOutcome(null);
    setAnswerOpen(false);
    setAnswerOutcome(null);
    setConversationView(null);
    setWorkflowView(null);
    setWorkflowHistoryView(null);
    void refresh();
  }

  async function openKnowledgeBase(knowledgeBase: KnowledgeBase, offset = 0, filenameQuery = '', preserveDraft = false,
    statusFilter: DocumentStatusFilter = 'all') {
    if (!selectedWorkspace || !isDocumentOffset(offset) || !isDocumentStatusFilter(statusFilter)) return;
    setResourceNotice('');
    let normalizedQuery: string;
    try { normalizedQuery = normalizeDocumentFilenameQuery(filenameQuery); }
    catch { return; }
    const { id, controller } = beginRequest();
    setSelectedKnowledgeBase(knowledgeBase);
    setDocumentOffset(offset);
    setDocumentFilenameQuery(normalizedQuery);
    setDocumentStatusFilter(statusFilter);
    if (!preserveDraft) {
      setDocumentFilenameDraft(normalizedQuery);
      setDocumentStatusDraft(statusFilter);
    }
    setDocuments([]);
    setSelectedDocument(null);
    setDocumentDetail(null);
    setChunks(null);
    setChunkOutcome(null);
    setEmbeddingOutcome(null);
    setSearchOpen(false);
    setSearchOutcome(null);
    setAnswerOpen(false);
    setAnswerOutcome(null);
    setConversationView(null);
    setWorkflowView(null);
    setWorkflowHistoryView(null);
    setBusy('documents');
    setError('');
    try {
      const rows = await listDocuments(selectedWorkspace.id, knowledgeBase.id, controller.signal, offset, normalizedQuery, statusFilter);
      if (isCurrent(id, controller)) setDocuments(rows);
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else if (failure instanceof ApiError && failure.status === 404) {
        setError('该知识库不存在或你已无权访问，请返回知识库列表。');
      } else setError(failure instanceof ApiError ? failure.message : '无法读取文档，请稍后重试。');
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function canReadDocumentList() {
    if (!session || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null) return false;
    if (session.expiresAt <= Date.now()) { reset('登录已到期，请重新登录。'); return false; }
    return selectedKnowledgeBase.workspaceId === selectedWorkspace.id;
  }

  function readDocumentPage(offset: number) {
    if (!canReadDocumentList() || !selectedKnowledgeBase || !isDocumentOffset(offset)) return;
    void openKnowledgeBase(selectedKnowledgeBase, offset, documentFilenameQuery, true, documentStatusFilter);
  }

  function findDocuments() {
    if (!canReadDocumentList() || !selectedKnowledgeBase || !isDocumentStatusFilter(documentStatusDraft)) return;
    let query: string;
    try { query = normalizeDocumentFilenameQuery(documentFilenameDraft); }
    catch { return; }
    void openKnowledgeBase(selectedKnowledgeBase, 0, query, false, documentStatusDraft);
  }

  function clearDocumentConditions() {
    if (!canReadDocumentList() || !selectedKnowledgeBase) return;
    void openKnowledgeBase(selectedKnowledgeBase, 0, '');
  }

  function changeDocumentFilenameDraft(value: string) {
    if (!canReadDocumentList()) return;
    setDocumentFilenameDraft(value);
  }

  function changeDocumentStatusDraft(value: DocumentStatusFilter) {
    if (!canReadDocumentList() || !isDocumentStatusFilter(value)) return;
    setDocumentStatusDraft(value);
  }

  function backToKnowledgeBases() {
    setResourceNotice('');
    if (selectedWorkspace) void openWorkspace(selectedWorkspace, knowledgeBaseOffset);
  }

  async function createDirectory(name: string) {
    if (!session || selectedKnowledgeBase || pending.current || busy !== null) return;
    if (session.expiresAt <= Date.now()) { reset('登录已到期，请重新登录。'); return; }
    const workspace = selectedWorkspace;
    const { id, controller } = beginRequest();
    setBusy('resource-create');
    setResourceNotice('');
    try {
      if (workspace) {
        const created = await createKnowledgeBase(workspace.id, name, controller.signal);
        if (isCurrent(id, controller)) void openKnowledgeBase(created);
      } else {
        const created = await createWorkspace(name, controller.signal);
        if (isCurrent(id, controller)) void openWorkspace(created);
      }
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setResourceNotice(failure instanceof ApiError ? failure.message : RESOURCE_CREATE_UNCONFIRMED);
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function readDocument(documentId: string, preserveOutcome = true) {
    if (!selectedWorkspace || !selectedKnowledgeBase) return;
    const { id, controller } = beginRequest();
    setDocumentDetail(null);
    setChunks(null);
    if (!preserveOutcome) {
      setChunkOutcome(null);
      setEmbeddingOutcome(null);
    }
    setBusy('document-detail');
    setError('');
    try {
      const detail = await getDocument(selectedWorkspace.id, selectedKnowledgeBase.id, documentId, controller.signal);
      if (!isCurrent(id, controller)) return;
      setDocumentDetail(detail);
      const rows = await listDocumentChunks(selectedWorkspace.id, selectedKnowledgeBase.id, documentId, controller.signal);
      if (isCurrent(id, controller)) {
        setChunks(rows);
        setChunkOutcome(current => current?.kind === 'confirmed' ? current : null);
        setEmbeddingOutcome(current => current?.kind === 'confirmed' ? current : null);
      }
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else if (failure instanceof ApiError && failure.status === 404) {
        setDocumentDetail(null);
        setError('该文档不存在或你已无权访问，请返回文档列表。');
      } else setError(failure instanceof ApiError ? failure.message : '无法读取文档与切块记录，请稍后重试。');
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function openDocument(document: KnowledgeDocument) {
    if (pending.current) return;
    setSelectedDocument(document);
    void readDocument(document.id, false);
  }

  function continueUploadedDocument() {
    if (!session || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null
      || selectedKnowledgeBase.workspaceId !== selectedWorkspace.id
      || uploadOutcome?.kind !== 'confirmed' || uploadOutcome.document.status !== 'parsed'
      || uploadOutcome.document.knowledgeBaseId !== selectedKnowledgeBase.id) return;
    // 已确认的上传结果持有目标 ID；第一页缺少该记录或刷新失败都不应阻断后续处理。
    const document = uploadOutcome.document;
    setUploadOutcome(null);
    openDocument(document);
  }

  function backToDocuments() {
    if (selectedKnowledgeBase) void openKnowledgeBase(selectedKnowledgeBase, documentOffset, documentFilenameQuery, true, documentStatusFilter);
  }

  function openSearch() {
    if (!selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null || error) return;
    setSearchOpen(true);
    setSearchOutcome(null);
    setAnswerOpen(false);
    setAnswerOutcome(null);
    setConversationView(null);
    setWorkflowView(null);
    setWorkflowHistoryView(null);
    setUploadOutcome(null);
    setError('');
  }

  async function search(query: string, strategy: SearchStrategy = 'vector') {
    if (!searchOpen || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null
      || !isSearchStrategy(strategy)) return;
    const workspaceId = selectedWorkspace.id;
    const knowledgeBaseId = selectedKnowledgeBase.id;
    const submittedQuery = query.trim();
    const { id, controller } = beginRequest();
    setBusy('search');
    setError('');
    setSearchOutcome(null);
    try {
      const result = await searchKnowledgeBase(workspaceId, knowledgeBaseId, submittedQuery, controller.signal, strategy);
      if (isCurrent(id, controller)) setSearchOutcome({ kind: 'confirmed', query: submittedQuery, result });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setSearchOutcome(failure instanceof SearchUnconfirmedError || !(failure instanceof ApiError)
        ? { kind: 'unconfirmed', message: SEARCH_UNCONFIRMED_MESSAGE }
        : { kind: 'rejected', message: failure.message });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function stopWaitingForSearch() {
    if (busy !== 'search') return;
    generation.current += 1;
    pending.current?.abort();
    pending.current = null;
    setBusy(null);
    setSearchOutcome({ kind: 'unconfirmed', message: SEARCH_UNCONFIRMED_MESSAGE });
  }

  function openAnswer() {
    if (!selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null || error) return;
    setAnswerOpen(true);
    setAnswerOutcome(null);
    setSearchOpen(false);
    setSearchOutcome(null);
    setConversationView(null);
    setWorkflowView(null);
    setWorkflowHistoryView(null);
    setUploadOutcome(null);
    setError('');
  }

  function openAnswerFromDocument() {
    if (!session || !selectedWorkspace || !selectedKnowledgeBase || !selectedDocument || !documentDetail
      || documentDetail.status !== 'ready' || documentDetail.id !== selectedDocument.id
      || documentDetail.knowledgeBaseId !== selectedKnowledgeBase.id
      || selectedDocument.knowledgeBaseId !== selectedKnowledgeBase.id
      || selectedKnowledgeBase.workspaceId !== selectedWorkspace.id
      || chunks === null || chunks.length === 0 || pending.current || busy !== null || error) return;
    setSelectedDocument(null);
    setDocumentDetail(null);
    setChunks(null);
    setChunkOutcome(null);
    setEmbeddingOutcome(null);
    openAnswer();
  }

  async function answer(question: string, strategy: SearchStrategy = 'vector', topK: AnswerTopK = 3, rerank: boolean = false) {
    if (!answerOpen || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null
      || !isSearchStrategy(strategy) || !isAnswerTopK(topK)) return;
    const workspaceId = selectedWorkspace.id;
    const knowledgeBaseId = selectedKnowledgeBase.id;
    const submittedQuestion = question.trim();
    const { id, controller } = beginRequest();
    setBusy('answer');
    setError('');
    setAnswerOutcome(null);
    try {
      const result = rerank
        ? await answerKnowledgeBase(workspaceId, knowledgeBaseId, submittedQuestion, controller.signal, strategy, topK, true)
        : await answerKnowledgeBase(workspaceId, knowledgeBaseId, submittedQuestion, controller.signal, strategy, topK);
      if (isCurrent(id, controller)) setAnswerOutcome({ kind: 'confirmed', question: submittedQuestion,
        submittedStrategy: strategy, submittedTopK: topK, result });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setAnswerOutcome(failure instanceof AnswerUnconfirmedError || !(failure instanceof ApiError)
        ? { kind: 'unconfirmed', message: ANSWER_UNCONFIRMED_MESSAGE,
          traceId: failure instanceof ApiError ? failure.traceId : null }
        : { kind: 'rejected', message: failure.message, traceId: failure.traceId });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function stopWaitingForAnswer() {
    if (busy !== 'answer') return;
    generation.current += 1;
    pending.current?.abort();
    pending.current = null;
    setBusy(null);
    setAnswerOutcome({ kind: 'unconfirmed', message: ANSWER_UNCONFIRMED_MESSAGE });
  }

  function exportAnswer() {
    if (!session || !answerOpen || !selectedWorkspace || !selectedKnowledgeBase
      || selectedKnowledgeBase.workspaceId !== selectedWorkspace.id
      || answerOutcome?.kind !== 'confirmed' || pending.current || busy !== null || error) return;
    if (session.expiresAt <= Date.now()) {
      reset('登录已到期，请重新登录。');
      return;
    }
    const confirmed = answerOutcome;
    try {
      downloadAnswerText({ workspaceName: selectedWorkspace.name, knowledgeBaseName: selectedKnowledgeBase.name,
        question: confirmed.question, submittedStrategy: confirmed.submittedStrategy,
        submittedTopK: confirmed.submittedTopK, result: confirmed.result });
      setAnswerOutcome(outcome => outcome === confirmed ? { ...outcome, exportStatus: 'requested' } : outcome);
    } catch {
      setAnswerOutcome(outcome => outcome === confirmed ? { ...outcome, exportStatus: 'failed' } : outcome);
    }
  }

  async function readAnswerSource(index: number) {
    if (!session || !answerOpen || !selectedWorkspace || !selectedKnowledgeBase
      || answerOutcome?.kind !== 'confirmed' || answerOutcome.result.abstained
      || !Number.isSafeInteger(index) || index < 0 || index >= answerOutcome.result.citations.length
      || pending.current || busy !== null) return;
    const confirmed = answerOutcome;
    const citation = confirmed.result.citations[index];
    const { id, controller } = beginRequest();
    setBusy('answer-source');
    setAnswerOutcome({ ...confirmed, source: { index, chunk: null, notice: null } });
    try {
      const chunk = await readAnswerCitationSource(selectedWorkspace.id, selectedKnowledgeBase.id, citation, controller.signal);
      if (isCurrent(id, controller)) setAnswerOutcome(outcome =>
        outcome?.kind === 'confirmed' && outcome.result === confirmed.result
          ? { ...outcome, source: { index, chunk, notice: null } } : outcome);
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setAnswerOutcome(outcome => outcome?.kind === 'confirmed' && outcome.result === confirmed.result
        ? { ...outcome, source: { index, chunk: null, notice: {
          message: failure instanceof AnswerCitationSourceError ? failure.message
            : '无法确认这条引文的当前来源段落，请稍后手动重新读取。',
          traceId: failure instanceof ApiError ? failure.traceId : null,
        } } } : outcome);
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function stopWaitingForAnswerSource() {
    if (busy !== 'answer-source') return;
    generation.current += 1;
    pending.current?.abort();
    pending.current = null;
    setBusy(null);
    setAnswerOutcome(outcome => outcome?.kind === 'confirmed' && outcome.source
      ? { ...outcome, source: { index: outcome.source.index, chunk: null,
        notice: { message: '已停止读取来源；可手动重新读取。', traceId: null } } } : outcome);
  }

  function closeAnswerSource() {
    if (!answerOpen || busy === 'logout') return;
    if (busy === 'answer-source') {
      generation.current += 1;
      pending.current?.abort();
      pending.current = null;
      setBusy(null);
    }
    setAnswerOutcome(outcome => outcome?.kind === 'confirmed' ? { ...outcome, source: undefined } : outcome);
  }

  function openConversation() {
    if (!selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null || error) return;
    setWorkflowView(null);
    setWorkflowHistoryView(null);
    setConversationView({ createAttempted: false, created: null, createOutcome: null,
      request: null, messageOutcome: null, snapshot: null, readError: '',
      conditions: null, conditionRequest: null, conditionNotice: '',
      executionRequest: null, executionResult: null, executionNotice: '' });
    setSearchOpen(false);
    setSearchOutcome(null);
    setAnswerOpen(false);
    setAnswerOutcome(null);
    setUploadOutcome(null);
    setError('');
  }

  async function createBusinessConversation() {
    if (!conversationView || conversationView.createAttempted || !selectedWorkspace || !selectedKnowledgeBase
        || pending.current || busy !== null) return;
    const workspaceId = selectedWorkspace.id;
    const knowledgeBaseId = selectedKnowledgeBase.id;
    const { id, controller } = beginRequest();
    setBusy('conversation-create');
    setError('');
    setConversationView(view => view && { ...view, createAttempted: true, createOutcome: null });
    try {
      const created = await createConversation(workspaceId, knowledgeBaseId, controller.signal);
      if (isCurrent(id, controller)) setConversationView(view => view && { ...view, created });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setConversationView(view => view && { ...view, createOutcome:
        failure instanceof ConversationUnconfirmedError || !(failure instanceof ApiError)
          ? { kind: 'unconfirmed', message: CONVERSATION_CREATE_UNCONFIRMED_MESSAGE }
          : { kind: 'rejected', message: failure.message } });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function sendFirstMessage(content: string) {
    if (!conversationView?.created || conversationView.request || !selectedWorkspace || !selectedKnowledgeBase
        || pending.current || busy !== null) return;
    const workspaceId = selectedWorkspace.id;
    const knowledgeBaseId = selectedKnowledgeBase.id;
    const conversationId = conversationView.created.id;
    const first: FirstMessageRequest = { requestId: crypto.randomUUID(), expectedVersion: 0, content: content.trim() };
    const { id, controller } = beginRequest();
    setBusy('conversation-message');
    setError('');
    setConversationView(view => view && { ...view, request: first, messageOutcome: null, snapshot: null, readError: '' });
    try {
      const result = await sendFirstConversationMessage(workspaceId, knowledgeBaseId, conversationId, first, controller.signal);
      if (isCurrent(id, controller)) setConversationView(view => view && { ...view, messageOutcome: { kind: 'confirmed', result },
        conditions: result.pending ? { version: 1, status: 'waiting_for_user', pending: result.pending, inputs: [] } : null });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setConversationView(view => view && { ...view, messageOutcome:
        failure instanceof ConversationUnconfirmedError || !(failure instanceof ApiError)
          ? { kind: 'unconfirmed', message: CONVERSATION_MESSAGE_UNCONFIRMED_MESSAGE }
          : { kind: 'rejected', message: failure.message } });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function supplementConversation(value: string) {
    if (!conversationView?.created || !conversationView.conditions || conversationView.conditionRequest
        || conversationView.conditionNotice || conversationView.conditions.status !== 'waiting_for_user'
        || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null) return;
    const previous = conversationView.conditions;
    const conversationId = conversationView.created.id;
    const submitted: ConditionRequest = { requestId: crypto.randomUUID(), expectedVersion: previous.version, value };
    const { id, controller } = beginRequest();
    setBusy('conversation-supplement');
    setConversationView(view => view && { ...view, conditionRequest: { ...submitted,
      label: previous.pending.current.label, unit: previous.pending.current.unit }, snapshot: null, readError: '' });
    try {
      const conditions = await submitConversationCondition(selectedWorkspace.id, selectedKnowledgeBase.id,
        conversationId, previous, submitted, controller.signal);
      if (isCurrent(id, controller)) setConversationView(view => view && { ...view, conditions, conditionRequest: null });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setConversationView(view => view && { ...view, conditionNotice:
        failure instanceof ConversationUnconfirmedError || !(failure instanceof ApiError)
          ? CONDITION_UNCONFIRMED_MESSAGE : `${failure.message} 后续补充已暂停。` });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function readCurrentConversation() {
    if (!conversationView?.created || !conversationView.request || !selectedWorkspace || !selectedKnowledgeBase
        || pending.current || busy !== null) return;
    const workspaceId = selectedWorkspace.id;
    const knowledgeBaseId = selectedKnowledgeBase.id;
    const conversationId = conversationView.created.id;
    const { id, controller } = beginRequest();
    setBusy('conversation-read');
    setError('');
    setConversationView(view => view && { ...view, snapshot: null, readError: '' });
    try {
      const snapshot = await getConversationSnapshot(workspaceId, knowledgeBaseId, conversationId, controller.signal);
      if (isCurrent(id, controller)) setConversationView(view => {
        if (!view) return view;
        const changed = view.conditions && (snapshot.version !== (view.executionResult?.version ?? view.conditions.version)
          || snapshot.status !== (view.executionResult ? 'completed' : view.conditions.status));
        return { ...view, snapshot,
          executionResult: changed ? null : view.executionResult,
          conditionNotice: changed ? '会话记录已变化，后续操作已暂停；读取状态不会恢复可提交的任务。' : view.conditionNotice };
      });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else if (failure instanceof ApiError && failure.status === 404) setConversationView(view => view && {
        ...view, snapshot: null, messageOutcome: null, conditions: null, executionResult: null, readError: failure.message,
        conditionNotice: view.conditions || view.conditionRequest ? '会话不可访问，后续补充已暂停。' : '',
      });
      else setConversationView(view => view && { ...view, readError:
        failure instanceof ApiError && !(failure instanceof ConversationUnconfirmedError) ? failure.message
          : '当前会话状态未确认，请按需重新读取；不会重发消息。' });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function markConversationInterrupted(activity: Busy) {
    if (activity === 'conversation-create') setConversationView(view => view && { ...view,
      createOutcome: { kind: 'unconfirmed', message: CONVERSATION_CREATE_UNCONFIRMED_MESSAGE } });
    if (activity === 'conversation-message') setConversationView(view => view && { ...view,
      messageOutcome: { kind: 'unconfirmed', message: CONVERSATION_MESSAGE_UNCONFIRMED_MESSAGE } });
    if (activity === 'conversation-supplement') setConversationView(view => view && { ...view,
      conditionNotice: CONDITION_UNCONFIRMED_MESSAGE });
    if (activity === 'conversation-execute') setConversationView(view => view && { ...view,
      executionNotice: BILLING_UNCONFIRMED_MESSAGE });
    if (activity === 'conversation-read') setConversationView(view => view && { ...view,
      readError: '当前会话状态未确认，请按需重新读取；不会重发消息。' });
  }

  function stopWaitingForConversation() {
    if (busy !== 'conversation-create' && busy !== 'conversation-message' && busy !== 'conversation-read'
        && busy !== 'conversation-supplement' && busy !== 'conversation-execute') return;
    generation.current += 1;
    pending.current?.abort();
    pending.current = null;
    markConversationInterrupted(busy);
    setBusy(null);
  }

  async function executeBilling() {
    if (!conversationView?.created || !conversationView.conditions || conversationView.executionRequest
        || conversationView.conditionRequest || conversationView.conditionNotice || conversationView.executionNotice
        || conversationView.conditions.status !== 'ready' || conversationView.conditions.pending.kind !== 'billing'
        || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null) return;
    const previous = conversationView.conditions;
    const submitted: BillingExecutionRequest = {
      requestId: crypto.randomUUID(), expectedVersion: previous.version, confirmed: true,
    };
    const { id, controller } = beginRequest();
    setBusy('conversation-execute');
    setConversationView(view => view && { ...view, executionRequest: submitted, snapshot: null, readError: '' });
    try {
      const executionResult = await executeConversationBilling(selectedWorkspace.id, selectedKnowledgeBase.id,
        conversationView.created.id, previous, submitted, controller.signal);
      if (isCurrent(id, controller)) setConversationView(view => view && { ...view, executionResult });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setConversationView(view => view && { ...view, executionNotice:
        failure instanceof ConversationUnconfirmedError || !(failure instanceof ApiError)
          ? BILLING_UNCONFIRMED_MESSAGE : `${failure.message} 本页不会再次执行。` });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function openWorkflowHistory() {
    if (!selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null || error) return;
    setSearchOpen(false); setSearchOutcome(null); setAnswerOpen(false); setAnswerOutcome(null);
    setConversationView(null); setWorkflowView(null); setUploadOutcome(null); setError('');
    setWorkflowHistoryView({ statusFilter: 'all', offset: 0, items: null, listNotice: null, selected: null, snapshot: null, readNotice: null,
      savedAnswer: null, savedAnswerNotice: null });
  }

  function changeWorkflowHistoryFilter(statusFilter: WorkflowHistoryStatusFilter) {
    if (!workflowHistoryView || pending.current || busy !== null
        || !isWorkflowHistoryStatusFilter(statusFilter) || statusFilter === workflowHistoryView.statusFilter) return;
    generation.current += 1;
    setError('');
    setWorkflowHistoryView({ statusFilter, offset: 0, items: null, listNotice: null, selected: null,
      snapshot: null, readNotice: null, savedAnswer: null, savedAnswerNotice: null });
  }

  async function listWorkflowHistory(offset = 0) {
    if (!workflowHistoryView || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null
        || !isWorkflowHistoryOffset(offset)) return;
    const { id, controller } = beginRequest();
    const statusFilter = workflowHistoryView.statusFilter;
    setBusy('workflow-history-list'); setError('');
    // Keep the requested page on failure/cancel, but never carry another page's task or answer into it.
    setWorkflowHistoryView({ statusFilter, offset, items: null, listNotice: null, selected: null, snapshot: null, readNotice: null,
      savedAnswer: null, savedAnswerNotice: null });
    try {
      const items = await listAnswerWorkflows(selectedWorkspace.id, selectedKnowledgeBase.id, controller.signal, offset, statusFilter);
      if (isCurrent(id, controller)) setWorkflowHistoryView(view => view && { ...view, items });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setWorkflowHistoryView(view => view && { ...view, listNotice: {
        message: failure instanceof ApiError ? failure.message : '工作流记录读取未确认，请按需重新读取。',
        traceId: failure instanceof ApiError ? failure.traceId : null } });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function readHistoryWorkflow(item: WorkflowHistoryItem) {
    if (!workflowHistoryView?.items?.includes(item) || item.strategy !== 'vector'
        || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null) return;
    const { id, controller } = beginRequest();
    setBusy('workflow-history-read'); setError('');
    setWorkflowHistoryView(view => view && { ...view, selected: item, snapshot: null, readNotice: null,
      savedAnswer: null, savedAnswerNotice: null });
    try {
      const snapshot = await readAnswerWorkflow(selectedWorkspace.id, selectedKnowledgeBase.id, item, controller.signal);
      if (isCurrent(id, controller)) setWorkflowHistoryView(view => view && { ...view, snapshot });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setWorkflowHistoryView(view => view && { ...view, readNotice: {
        message: failure instanceof ApiError && !(failure instanceof WorkflowUnconfirmedError) ? failure.message : WORKFLOW_NOTICES.read,
        traceId: failure instanceof ApiError ? failure.traceId : null } });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function readHistoryAnswer() {
    if (!workflowHistoryView?.selected || !workflowHistoryView.snapshot
        || !canReadSavedWorkflowAnswer(workflowHistoryView.snapshot)
        || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null) return;
    const selected = workflowHistoryView.selected, snapshot = workflowHistoryView.snapshot;
    const { id, controller } = beginRequest();
    setBusy('workflow-history-answer'); setError('');
    setWorkflowHistoryView(view => view && { ...view, savedAnswer: null, savedAnswerNotice: null });
    try {
      const savedAnswer = await readSavedWorkflowAnswer(selectedWorkspace.id, selectedKnowledgeBase.id,
        selected, snapshot, controller.signal);
      if (isCurrent(id, controller)) setWorkflowHistoryView(view => view && { ...view, savedAnswer });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setWorkflowHistoryView(view => view && { ...view, snapshot: null, savedAnswer: null, savedAnswerNotice: {
        message: failure instanceof ApiError && !(failure instanceof WorkflowUnconfirmedError)
          ? failure.message : WORKFLOW_NOTICES['answer-read'],
        traceId: failure instanceof ApiError ? failure.traceId : null } });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function markHistoryInterrupted(activity: Busy) {
    if (activity !== 'workflow-history-list' && activity !== 'workflow-history-read' && activity !== 'workflow-history-answer') return;
    setWorkflowHistoryView(view => view && { ...view, snapshot: null, savedAnswer: null,
      listNotice: activity === 'workflow-history-list' ? { message: '工作流记录读取已停止，请按需重新读取。', traceId: null } : view.listNotice,
      readNotice: activity === 'workflow-history-read' ? { message: WORKFLOW_NOTICES.read, traceId: null } : view.readNotice,
      savedAnswerNotice: activity === 'workflow-history-answer'
        ? { message: WORKFLOW_NOTICES['answer-read'], traceId: null } : view.savedAnswerNotice });
  }

  function stopWaitingForHistory() {
    if (busy !== 'workflow-history-list' && busy !== 'workflow-history-read' && busy !== 'workflow-history-answer') return;
    generation.current += 1; pending.current?.abort(); pending.current = null;
    markHistoryInterrupted(busy); setBusy(null);
  }

  function openWorkflow() {
    if (!selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null || error) return;
    setSearchOpen(false); setSearchOutcome(null); setAnswerOpen(false); setAnswerOutcome(null);
    setConversationView(null); setWorkflowHistoryView(null); setUploadOutcome(null); setError('');
    setWorkflowView({ creation: null, created: null, createNotice: '', execution: null, receipt: null,
      executeNotice: '', snapshot: null, readNotice: null, blocked: false,
      resumeRequest: null, resumeReceipt: null, resumeNotice: '', savedAnswer: null, savedAnswerNotice: null });
  }

  async function createWorkflow(question: string) {
    if (!workflowView || workflowView.creation || !selectedWorkspace || !selectedKnowledgeBase
        || pending.current || busy !== null) return;
    const creation: WorkflowCreation = { requestId: crypto.randomUUID(), question: question.trim() };
    const { id, controller } = beginRequest();
    setBusy('workflow-create'); setError('');
    setWorkflowView(view => view && { ...view, creation, createNotice: '' });
    try {
      const created = await createAnswerWorkflow(selectedWorkspace.id, selectedKnowledgeBase.id, creation, controller.signal);
      if (isCurrent(id, controller)) setWorkflowView(view => view && { ...view, created });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setWorkflowView(view => view && { ...view, blocked: true, createNotice:
        failure instanceof ApiError && !(failure instanceof WorkflowUnconfirmedError) ? failure.message : WORKFLOW_NOTICES.create });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function executeWorkflow() {
    if (!workflowView?.created || workflowView.execution || workflowView.blocked || !selectedWorkspace || !selectedKnowledgeBase
        || pending.current || busy !== null) return;
    const created = workflowView.created;
    const execution: WorkflowExecution = { requestId: crypto.randomUUID(), expectedVersion: 0 };
    const { id, controller } = beginRequest();
    setBusy('workflow-execute'); setError('');
    setWorkflowView(view => view && { ...view, execution, receipt: null, executeNotice: '', snapshot: null, readNotice: null,
      savedAnswer: null, savedAnswerNotice: null });
    try {
      const receipt = await executeAnswerWorkflow(selectedWorkspace.id, selectedKnowledgeBase.id, created, execution, controller.signal);
      if (isCurrent(id, controller)) setWorkflowView(view => view && { ...view, receipt, blocked: true });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setWorkflowView(view => view && { ...view, blocked: true, executeNotice:
        failure instanceof ApiError && !(failure instanceof WorkflowUnconfirmedError) ? failure.message : WORKFLOW_NOTICES.execute });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function readWorkflow() {
    if (!workflowView?.created || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null) return;
    const created = workflowView.created;
    const { id, controller } = beginRequest();
    setBusy('workflow-read'); setError('');
    setWorkflowView(view => view && { ...view, snapshot: null, readNotice: null, savedAnswer: null, savedAnswerNotice: null });
    try {
      const snapshot = await readAnswerWorkflow(selectedWorkspace.id, selectedKnowledgeBase.id, created, controller.signal);
      if (isCurrent(id, controller)) setWorkflowView(view => {
        if (!view) return view;
        const previous = view.resumeReceipt?.workflow ?? view.receipt?.workflow ?? created;
        const checkpointMismatch = !view.resumeRequest && view.receipt?.status === 'failed'
          && previous.nextStep === 'generate' && previous.retryable && sameWorkflowMeta(snapshot, previous)
          && !canResumeWorkflow(view.receipt, snapshot);
        const changed = !sameWorkflowMeta(snapshot, previous) || checkpointMismatch;
        return { ...view, snapshot, blocked: view.blocked || changed,
          receipt: changed ? null : view.receipt, resumeReceipt: changed ? null : view.resumeReceipt,
          readNotice: changed ? { message: '当前任务记录已变化，本页暂停写入；读取状态不会确认本次执行回执或解锁重发。',
            traceId: null } : null };
      });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setWorkflowView(view => view && { ...view,
        receipt: failure instanceof ApiError && failure.status === 404 ? null : view.receipt,
        resumeReceipt: failure instanceof ApiError && failure.status === 404 ? null : view.resumeReceipt,
        blocked: view.blocked || (failure instanceof ApiError && failure.status === 404), readNotice: {
          message: failure instanceof ApiError && !(failure instanceof WorkflowUnconfirmedError)
            ? failure.message : WORKFLOW_NOTICES.read,
          traceId: failure instanceof ApiError ? failure.traceId : null } });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function readWorkflowAnswer() {
    if (!workflowView?.created || !workflowView.snapshot || !canReadSavedWorkflowAnswer(workflowView.snapshot)
        || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null) return;
    const created = workflowView.created, snapshot = workflowView.snapshot;
    const { id, controller } = beginRequest();
    setBusy('workflow-answer-read'); setError('');
    // A fresh source check replaces previously displayed bodies as one unit.
    setWorkflowView(view => view && { ...view, savedAnswer: null, savedAnswerNotice: null,
      receipt: null, resumeReceipt: null, blocked: true });
    try {
      const savedAnswer = await readSavedWorkflowAnswer(selectedWorkspace.id, selectedKnowledgeBase.id,
        created, snapshot, controller.signal);
      if (isCurrent(id, controller)) setWorkflowView(view => view && { ...view, savedAnswer });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setWorkflowView(view => view && { ...view, snapshot: null, savedAnswer: null, savedAnswerNotice: {
        message: failure instanceof ApiError && !(failure instanceof WorkflowUnconfirmedError)
          ? failure.message : WORKFLOW_NOTICES['answer-read'],
        traceId: failure instanceof ApiError ? failure.traceId : null } });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function resumeWorkflow() {
    if (!workflowView?.created || !workflowView.receipt || !workflowView.snapshot || workflowView.resumeRequest
        || workflowView.readNotice || !canResumeWorkflow(workflowView.receipt, workflowView.snapshot)
        || !selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null) return;
    const failure = workflowView.receipt, current = workflowView.snapshot;
    const submitted: WorkflowResume = { requestId: crypto.randomUUID(), expectedVersion: current.version, confirmed: true };
    const { id, controller } = beginRequest();
    setBusy('workflow-resume'); setError('');
    setWorkflowView(view => view && { ...view, resumeRequest: submitted, resumeReceipt: null,
      resumeNotice: '', snapshot: null, readNotice: null, savedAnswer: null, savedAnswerNotice: null });
    try {
      const resumeReceipt = await resumeAnswerWorkflow(selectedWorkspace.id, selectedKnowledgeBase.id,
        failure, current, submitted, controller.signal);
      if (isCurrent(id, controller)) setWorkflowView(view => view && { ...view, resumeReceipt });
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else setWorkflowView(view => view && { ...view, resumeNotice:
        failure instanceof ApiError && !(failure instanceof WorkflowUnconfirmedError) ? failure.message : WORKFLOW_NOTICES.resume });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function markWorkflowInterrupted(activity: Busy) {
    const stage = activity === 'workflow-create' ? 'create' : activity === 'workflow-execute' ? 'execute'
      : activity === 'workflow-resume' ? 'resume' : activity === 'workflow-read' ? 'read'
        : activity === 'workflow-answer-read' ? 'answer-read' : null;
    if (!stage) return;
    setWorkflowView(view => view && { ...view, blocked: view.blocked || (stage !== 'read' && stage !== 'answer-read'),
      createNotice: stage === 'create' ? WORKFLOW_NOTICES.create : view.createNotice,
      executeNotice: stage === 'execute' ? WORKFLOW_NOTICES.execute : view.executeNotice,
      resumeNotice: stage === 'resume' ? WORKFLOW_NOTICES.resume : view.resumeNotice,
      readNotice: stage === 'read' ? { message: WORKFLOW_NOTICES.read, traceId: null } : view.readNotice,
      savedAnswer: stage === 'answer-read' ? null : view.savedAnswer,
      snapshot: stage === 'answer-read' ? null : view.snapshot,
      savedAnswerNotice: stage === 'answer-read'
        ? { message: WORKFLOW_NOTICES['answer-read'], traceId: null } : view.savedAnswerNotice });
  }

  function stopWaitingForWorkflow() {
    if (busy !== 'workflow-create' && busy !== 'workflow-execute' && busy !== 'workflow-read'
        && busy !== 'workflow-resume' && busy !== 'workflow-answer-read') return;
    generation.current += 1; pending.current?.abort(); pending.current = null;
    markWorkflowInterrupted(busy); setBusy(null);
  }

  async function chunkDocument() {
    if (!selectedWorkspace || !selectedKnowledgeBase || !selectedDocument || !documentDetail
        || chunks === null || error || pending.current || busy !== null
        || (documentDetail.status !== 'parsed' && documentDetail.status !== 'ready')) return;
    const workspaceId = selectedWorkspace.id;
    const knowledgeBaseId = selectedKnowledgeBase.id;
    const documentId = selectedDocument.id;
    const { id, controller } = beginRequest();
    setBusy('chunking');
    setChunkOutcome(null);
    setChunks(null);
    try {
      const rows = await createDocumentChunks(workspaceId, knowledgeBaseId, documentId, controller.signal);
      if (!isCurrent(id, controller)) return;
      setChunks(rows);
      setChunkOutcome({ kind: 'confirmed', count: rows.length });
      // 切块结果与最新文档状态分别确认，读取故障不撤销已确认的切块响应。
      setDocumentDetail(null);
      setBusy('document-detail');
      try {
        const detail = await getDocument(workspaceId, knowledgeBaseId, documentId, controller.signal);
        if (isCurrent(id, controller)) setDocumentDetail(detail);
      } catch (failure) {
        if (!isCurrent(id, controller)) return;
        if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
        else {
          if (failure instanceof ApiError && failure.status === 404) setChunks(null);
          setError('切块响应已确认，但文档最新状态未确认。' + (failure instanceof ApiError
            ? failure.message : '请刷新后核对。'));
        }
      }
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else {
        setDocumentDetail(null);
        setChunkOutcome(failure instanceof ChunkUnconfirmedError || !(failure instanceof ApiError)
          ? { kind: 'unconfirmed', message: CHUNK_UNCONFIRMED_MESSAGE }
          : { kind: 'rejected', message: failure.message });
      }
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function stopWaitingForChunking() {
    if (busy !== 'chunking') return;
    generation.current += 1;
    pending.current?.abort();
    pending.current = null;
    setBusy(null);
    setDocumentDetail(null);
    setChunks(null);
    setChunkOutcome({ kind: 'unconfirmed', message: CHUNK_UNCONFIRMED_MESSAGE });
  }

  async function embedDocument(maxChunks: number) {
    if (!selectedWorkspace || !selectedKnowledgeBase || !selectedDocument || !documentDetail
        || chunks === null || chunks.length === 0 || error || pending.current || busy !== null
        || (documentDetail.status !== 'parsed' && documentDetail.status !== 'ready')
        || !Number.isSafeInteger(maxChunks) || maxChunks < 1 || maxChunks > 1000
        || (documentDetail.status === 'parsed' && chunks.length > maxChunks)) return;
    const workspaceId = selectedWorkspace.id;
    const knowledgeBaseId = selectedKnowledgeBase.id;
    const documentId = selectedDocument.id;
    const expectedChunkCount = chunks.length;
    const { id, controller } = beginRequest();
    setBusy('embedding');
    setEmbeddingOutcome(null);
    try {
      const result = await createDocumentEmbeddings(workspaceId, knowledgeBaseId, documentId, maxChunks, controller.signal);
      if (!isCurrent(id, controller)) return;
      if (result.chunkCount !== expectedChunkCount) throw new EmbeddingUnconfirmedError();
      setEmbeddingOutcome({ kind: 'confirmed', result });
      setDocumentDetail(null);
      setBusy('document-detail');
      try {
        const detail = await getDocument(workspaceId, knowledgeBaseId, documentId, controller.signal);
        if (isCurrent(id, controller)) setDocumentDetail(detail);
      } catch (failure) {
        if (!isCurrent(id, controller)) return;
        if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
        else {
          if (failure instanceof ApiError && failure.status === 404) setChunks(null);
          setError('向量化成功响应已校验，但文档最新状态未确认。' + (failure instanceof ApiError
            ? failure.message : '请刷新后核对。'));
        }
      }
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else {
        setDocumentDetail(null);
        setChunks(null);
        setEmbeddingOutcome(failure instanceof EmbeddingUnconfirmedError || !(failure instanceof ApiError)
          ? { kind: 'unconfirmed', message: EMBEDDING_UNCONFIRMED_MESSAGE }
          : { kind: 'rejected', message: failure.message });
      }
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function stopWaitingForEmbedding() {
    if (busy !== 'embedding') return;
    generation.current += 1;
    pending.current?.abort();
    pending.current = null;
    setBusy(null);
    setDocumentDetail(null);
    setChunks(null);
    setEmbeddingOutcome({ kind: 'unconfirmed', message: EMBEDDING_UNCONFIRMED_MESSAGE });
  }

  async function upload(file: File) {
    if (!selectedWorkspace || !selectedKnowledgeBase || pending.current || busy !== null) return;
    const workspace = selectedWorkspace;
    const knowledgeBase = selectedKnowledgeBase;
    const { id, controller } = beginRequest();
    setBusy('upload');
    setUploadOutcome(null);
    try {
      const document = await uploadDocument(workspace.id, knowledgeBase.id, file, controller.signal);
      if (!isCurrent(id, controller)) return;
      setUploadOutcome({ kind: 'confirmed', document });
      // 列表受当前查询与页码限制；刷新失败也不能抹去已确认的本次上传结果。
      await openKnowledgeBase(knowledgeBase, documentOffset, documentFilenameQuery, true, documentStatusFilter);
    } catch (failure) {
      if (!isCurrent(id, controller)) return;
      if (failure instanceof ApiError && failure.status === 401) reset(failure.message);
      else if (failure instanceof UploadUnconfirmedError) {
        setUploadOutcome({ kind: 'unconfirmed', message: failure.message });
      } else if (failure instanceof ApiError) {
        setUploadOutcome({ kind: 'rejected', message: failure.message });
      } else setUploadOutcome({ kind: 'unconfirmed', message: UPLOAD_UNCONFIRMED_MESSAGE });
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  function stopWaitingForUpload() {
    if (busy !== 'upload') return;
    generation.current += 1;
    pending.current?.abort();
    pending.current = null;
    setBusy(null);
    setUploadOutcome({ kind: 'unconfirmed', message: UPLOAD_UNCONFIRMED_MESSAGE });
  }

  async function exit() {
    if (busy === 'resource-create') setResourceNotice(RESOURCE_CREATE_UNCONFIRMED);
    setWorkflowView(view => view && { ...view,
      readNotice: view.readNotice && { ...view.readNotice, traceId: null },
      savedAnswerNotice: view.savedAnswerNotice && { ...view.savedAnswerNotice, traceId: null } });
    setWorkflowHistoryView(view => view && { ...view,
      listNotice: view.listNotice && { ...view.listNotice, traceId: null },
      readNotice: view.readNotice && { ...view.readNotice, traceId: null },
      savedAnswerNotice: view.savedAnswerNotice && { ...view.savedAnswerNotice, traceId: null } });
    if (answerOpen) {
      setAnswerOutcome(outcome => outcome?.kind === 'confirmed' ? { ...outcome, source: undefined, exportStatus: undefined }
        : outcome ? { kind: outcome.kind, message: outcome.message } : outcome);
    }
    markConversationInterrupted(busy);
    markWorkflowInterrupted(busy);
    markHistoryInterrupted(busy);
    if (busy === 'answer') {
      setAnswerOutcome({ kind: 'unconfirmed', message: ANSWER_UNCONFIRMED_MESSAGE });
    }
    if (busy === 'search') {
      setSearchOutcome({ kind: 'unconfirmed', message: SEARCH_UNCONFIRMED_MESSAGE });
    }
    if (busy === 'upload') {
      setUploadOutcome({ kind: 'unconfirmed', message: UPLOAD_UNCONFIRMED_MESSAGE });
    }
    if (busy === 'chunking') {
      setDocumentDetail(null);
      setChunks(null);
      setChunkOutcome({ kind: 'unconfirmed', message: CHUNK_UNCONFIRMED_MESSAGE });
    }
    if (busy === 'embedding') {
      setDocumentDetail(null);
      setChunks(null);
      setEmbeddingOutcome({ kind: 'unconfirmed', message: EMBEDDING_UNCONFIRMED_MESSAGE });
    }
    const { id, controller } = beginRequest();
    setBusy('logout');
    setError('');
    try {
      await logout(controller.signal);
      if (isCurrent(id, controller)) reset();
    } catch (failure) {
      if (isCurrent(id, controller)) setError('退出尚未确认。' + (
        failure instanceof ApiError ? failure.message : '请重试退出。'
      ));
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (pending.current) return;
    const submittedPassword = password;
    setPassword('');
    const { id, controller } = beginRequest();
    setBusy('login');
    setError('');
    try {
      const authenticated = await login(username, submittedPassword, controller.signal);
      if (!isCurrent(id, controller)) return;
      setSession(authenticated);
      setPhase('workspace');
      await refresh();
    } catch (failure) {
      if (isCurrent(id, controller)) reset(
        failure instanceof ApiError ? failure.message : '无法完成登录，请稍后重试。',
      );
    } finally {
      if (isCurrent(id, controller)) { setBusy(null); pending.current = null; }
    }
  }

  const inKnowledgeBase = Boolean(session && selectedWorkspace && selectedKnowledgeBase);
  const activeNav: 'documents' | 'answer' | 'search' | 'conversation' | 'workflow' | 'history' =
    workflowHistoryView ? 'history'
      : workflowView ? 'workflow'
        : conversationView ? 'conversation'
          : answerOpen ? 'answer'
            : searchOpen ? 'search'
              : 'documents';
  const navDisabled = busy !== null || (activeNav === 'documents' && !!error);
  const activeSectionLabel =
    activeNav === 'answer' ? '引用问答'
      : activeNav === 'search' ? '检索知识库'
        : activeNav === 'conversation' ? '会话问答'
          : activeNav === 'workflow' ? '问答工作流'
            : activeNav === 'history' ? '工作流记录'
              : selectedDocument ? `文档详情 · ${selectedDocument.originalFilename}`
                : '文档管理';

  return (
    <div className={inKnowledgeBase ? 'app-shell has-sidebar' : 'app-shell'}>
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">CF</span>
          <span className="brand-copy">
            <span className="brand-name">CiteFlow</span>
            <span className="brand-sub">可溯源知识与 Agent 工作台</span>
          </span>
          {inKnowledgeBase && selectedWorkspace && selectedKnowledgeBase && (
            <nav className="topbar-breadcrumb" aria-label="当前位置">
              <span className="crumb-sep">/</span>
              <span className="crumb-item">{selectedWorkspace.name}</span>
              <span className="crumb-sep">/</span>
              <span className="crumb-item">{selectedKnowledgeBase.name}</span>
              <span className="crumb-sep">/</span>
              <span className="crumb-current">{activeSectionLabel}</span>
            </nav>
          )}
        </div>
        {session && <div className="account">
          <span className="account-pill">当前账号：{session.user.username}</span>
          <button className="button secondary" disabled={busy === 'logout'} onClick={() => void exit()}>
            {busy === 'logout' ? '正在退出…' : '退出登录'}
          </button>
        </div>}
      </header>

      <div className={inKnowledgeBase ? 'workbench-layout' : 'single-layout'}>
        {inKnowledgeBase && selectedWorkspace && selectedKnowledgeBase && (
          <aside className="sidebar" aria-label="知识库工作台导航">
            <div className="sidebar-scope">
              <div className="sidebar-scope-label">当前知识库</div>
              <div className="sidebar-scope-name">{selectedKnowledgeBase.name}</div>
              <div className="sidebar-scope-space">{selectedWorkspace.name}</div>
            </div>

            <div className="sidebar-group">
              <div className="sidebar-group-title">问答与检索</div>
              <button
                type="button"
                className={`sidebar-nav-item ${activeNav === 'answer' ? 'is-active' : ''}`}
                disabled={navDisabled && activeNav !== 'answer'}
                aria-current={activeNav === 'answer' ? 'page' : undefined}
                onClick={openAnswer}
              >
                <span className="nav-icon" aria-hidden="true">✦</span>
                <span>引用问答</span>
              </button>
              <button
                type="button"
                className={`sidebar-nav-item ${activeNav === 'search' ? 'is-active' : ''}`}
                disabled={navDisabled && activeNav !== 'search'}
                aria-current={activeNav === 'search' ? 'page' : undefined}
                onClick={openSearch}
              >
                <span className="nav-icon" aria-hidden="true">⌕</span>
                <span>检索知识库</span>
              </button>
              <button
                type="button"
                className={`sidebar-nav-item ${activeNav === 'conversation' ? 'is-active' : ''}`}
                disabled={navDisabled && activeNav !== 'conversation'}
                aria-current={activeNav === 'conversation' ? 'page' : undefined}
                onClick={openConversation}
              >
                <span className="nav-icon" aria-hidden="true">◎</span>
                <span>会话问答</span>
              </button>
            </div>

            <div className="sidebar-group">
              <div className="sidebar-group-title">资料管理</div>
              <button
                type="button"
                className={`sidebar-nav-item ${activeNav === 'documents' ? 'is-active' : ''}`}
                disabled={busy === 'logout'}
                aria-current={activeNav === 'documents' ? 'page' : undefined}
                onClick={backToDocuments}
              >
                <span className="nav-icon" aria-hidden="true">▤</span>
                <span>文档管理</span>
              </button>
            </div>

            <div className="sidebar-group">
              <div className="sidebar-group-title">流程与审计</div>
              <button
                type="button"
                className={`sidebar-nav-item ${activeNav === 'workflow' ? 'is-active' : ''}`}
                disabled={navDisabled && activeNav !== 'workflow'}
                aria-current={activeNav === 'workflow' ? 'page' : undefined}
                onClick={openWorkflow}
              >
                <span className="nav-icon" aria-hidden="true">⟁</span>
                <span>问答工作流</span>
              </button>
              <button
                type="button"
                className={`sidebar-nav-item ${activeNav === 'history' ? 'is-active' : ''}`}
                disabled={navDisabled && activeNav !== 'history'}
                aria-current={activeNav === 'history' ? 'page' : undefined}
                onClick={openWorkflowHistory}
              >
                <span className="nav-icon" aria-hidden="true">◷</span>
                <span>工作流记录</span>
              </button>
            </div>

            <div className="sidebar-footer-tip">
              <strong>使用提示</strong>
              <p>先在“文档管理”确保资料状态为“可检索”，再点“引用问答”体验带原文高亮的溯源回答。</p>
            </div>
          </aside>
        )}

      <main className={session ? (inKnowledgeBase ? 'workbench-main' : 'workspace-page') : 'login-page'}>
        {phase === 'restoring' ? <section className="login-card" aria-labelledby="restore-title">
          <h1 id="restore-title">正在恢复登录</h1>
          <p className="intro" role="status">正在向后端核实当前登录状态…</p>
        </section> : phase === 'restore-error' ? <section className="login-card" aria-labelledby="restore-error-title">
          <h1 id="restore-error-title">暂时无法恢复登录</h1>
          <p className="message error" role="alert">{error}</p>
          <p className="intro">请检查后端连接后重试，或清除本浏览器登录后返回登录页。</p>
          <div className="recovery-actions">
            <button className="button primary" disabled={busy === 'logout'} onClick={() => void restore()}>重试恢复</button>
            <button className="button secondary" disabled={busy === 'logout'} onClick={() => void exit()}>
              {busy === 'logout' ? '正在退出…' : '返回登录'}
            </button>
          </div>
        </section> : !session ? <section className="login-card" aria-labelledby="login-title">
          <p className="eyebrow">欢迎使用 CiteFlow</p>
          <h1 id="login-title">登录工作空间</h1>
          <p className="intro">使用已有账号，进入可溯源企业知识与 Agent 工作台。</p>
          {error && <p className="message error" role="alert">{error}</p>}
          <form onSubmit={submit} aria-busy={busy === 'login'}>
            <label htmlFor="username">用户名</label>
            <input id="username" name="username" autoComplete="username" required maxLength={32}
              value={username} onChange={event => setUsername(event.target.value)} disabled={busy === 'login'} />
            <label htmlFor="password">密码</label>
            <input id="password" name="password" type="password" autoComplete="current-password"
              required maxLength={256} value={password} onChange={event => setPassword(event.target.value)}
              disabled={busy === 'login'} />
            <button className="button primary" type="submit" disabled={busy === 'login'}>
              {busy === 'login' ? '正在登录…' : '登录'}
            </button>
            {busy === 'login' && <button className="button secondary" type="button"
              onClick={() => reset('已停止等待登录结果。登录可能已在后端生效，可尝试恢复登录。')}>取消登录</button>}
          </form>
          {error && busy !== 'login' && <button className="button secondary" onClick={() => void restore()}>恢复已有登录</button>}
          <p className="session-note">登录后最多保持 30 分钟，刷新或重新打开网页不会延长有效期。请在共用设备上主动退出。</p>
        </section> : selectedWorkspace && selectedKnowledgeBase && workflowHistoryView ? <WorkflowHistory
          workspaceName={selectedWorkspace.name} knowledgeBaseName={selectedKnowledgeBase.name}
          activity={busy === 'workflow-history-list' ? 'listing' : busy === 'workflow-history-read' ? 'reading'
            : busy === 'workflow-history-answer' ? 'answer-reading' : busy === 'logout' ? 'logout' : 'idle'}
          view={workflowHistoryView} error={error} onList={offset => void listWorkflowHistory(offset)}
          onFilterChange={changeWorkflowHistoryFilter}
          onSelect={item => void readHistoryWorkflow(item)}
          onRead={() => { if (workflowHistoryView.selected) void readHistoryWorkflow(workflowHistoryView.selected); }}
          onReadAnswer={() => void readHistoryAnswer()} onCancel={stopWaitingForHistory} onBack={backToDocuments}
        /> : selectedWorkspace && selectedKnowledgeBase && workflowView ? <KnowledgeWorkflow
          key={`${selectedWorkspace.id}/${selectedKnowledgeBase.id}`}
          workspaceName={selectedWorkspace.name} knowledgeBaseName={selectedKnowledgeBase.name}
          activity={busy === 'workflow-create' ? 'creating' : busy === 'workflow-execute' ? 'executing'
            : busy === 'workflow-resume' ? 'resuming' : busy === 'workflow-read' ? 'reading'
              : busy === 'workflow-answer-read' ? 'answer-reading' : busy === 'logout' ? 'logout' : 'idle'}
          view={workflowView} error={error} onCreate={question => void createWorkflow(question)}
          onExecute={() => void executeWorkflow()} onRead={() => void readWorkflow()}
          onResume={() => void resumeWorkflow()} onReadAnswer={() => void readWorkflowAnswer()}
          onCancel={stopWaitingForWorkflow} onBack={backToDocuments}
        /> : selectedWorkspace && selectedKnowledgeBase && conversationView ? <KnowledgeConversation
          key={`${selectedWorkspace.id}/${selectedKnowledgeBase.id}`}
          workspaceName={selectedWorkspace.name} knowledgeBaseName={selectedKnowledgeBase.name}
          activity={busy === 'conversation-create' ? 'creating' : busy === 'conversation-message' ? 'sending'
            : busy === 'conversation-supplement' ? 'supplementing' : busy === 'conversation-execute' ? 'executing'
              : busy === 'conversation-read' ? 'reading' : busy === 'logout' ? 'logout' : 'idle'}
          view={conversationView} error={error} onCreate={() => void createBusinessConversation()}
          onSend={content => void sendFirstMessage(content)} onRead={() => void readCurrentConversation()}
          onSupplement={value => void supplementConversation(value)}
          onExecute={() => void executeBilling()}
          onCancel={stopWaitingForConversation} onBack={backToDocuments}
        /> : selectedWorkspace && selectedKnowledgeBase && answerOpen ? <KnowledgeAnswer
          key={`${selectedWorkspace.id}/${selectedKnowledgeBase.id}`}
          workspaceName={selectedWorkspace.name} knowledgeBaseName={selectedKnowledgeBase.name}
          activity={busy === 'answer' ? 'answering' : busy === 'answer-source' ? 'reading-source'
            : busy === 'logout' ? 'logout' : 'idle'}
          outcome={answerOutcome} error={error} onAnswer={(question, strategy, topK, rerank) => void answer(question, strategy, topK, rerank)}
          onCancel={stopWaitingForAnswer} onBack={backToDocuments}
          onReadSource={index => void readAnswerSource(index)} onCancelSource={stopWaitingForAnswerSource}
          onCloseSource={closeAnswerSource} onExport={exportAnswer}
        /> : selectedWorkspace && selectedKnowledgeBase && searchOpen ? <KnowledgeSearch
          key={`${selectedWorkspace.id}/${selectedKnowledgeBase.id}`}
          workspaceName={selectedWorkspace.name} knowledgeBaseName={selectedKnowledgeBase.name}
          activity={busy === 'search' ? 'searching' : busy === 'logout' ? 'logout' : 'idle'}
          outcome={searchOutcome} error={error} onSearch={(query, strategy) => void search(query, strategy)}
          onCancel={stopWaitingForSearch} onBack={backToDocuments}
        /> : selectedWorkspace && selectedKnowledgeBase && selectedDocument ? <DocumentProcessing
          workspaceName={selectedWorkspace.name} knowledgeBaseName={selectedKnowledgeBase.name}
          documentName={selectedDocument.originalFilename} document={documentDetail} chunks={chunks}
          error={error} outcome={chunkOutcome}
          activity={busy === 'document-detail' ? 'loading' : busy === 'chunking' ? 'chunking'
            : busy === 'embedding' ? 'embedding' : busy === 'logout' ? 'logout' : 'idle'}
          onBack={backToDocuments} onRefresh={() => void readDocument(selectedDocument.id)}
          onChunk={() => void chunkDocument()} onCancel={stopWaitingForChunking}
          onOpenAnswer={openAnswerFromDocument}
        >
          <DocumentEmbedding key={`${selectedWorkspace.id}/${selectedKnowledgeBase.id}/${selectedDocument.id}`}
            document={documentDetail} chunks={chunks} outcome={embeddingOutcome}
            activity={busy === 'embedding' ? 'embedding' : busy !== null || !!error ? 'blocked' : 'idle'}
            onEmbed={maxChunks => void embedDocument(maxChunks)} onCancel={stopWaitingForEmbedding} />
        </DocumentProcessing> : selectedWorkspace && selectedKnowledgeBase ? <DocumentList
          workspaceName={selectedWorkspace.name} knowledgeBaseName={selectedKnowledgeBase.name}
          documents={documents} error={error}
          activity={busy === 'documents' ? 'loading' : busy === 'logout' ? 'logout'
            : busy === 'upload' ? 'uploading' : 'idle'}
          onBack={backToKnowledgeBases} onRefresh={() => readDocumentPage(documentOffset)}
          filenameDraft={documentFilenameDraft} filenameQuery={documentFilenameQuery} offset={documentOffset}
          statusDraft={documentStatusDraft} statusFilter={documentStatusFilter} onStatusDraftChange={changeDocumentStatusDraft}
          onFilenameDraftChange={changeDocumentFilenameDraft} onFind={findDocuments}
          onClearFilename={clearDocumentConditions} onPage={readDocumentPage}
          onOpenDocument={openDocument}
        >
          <DocumentUpload key={`${selectedWorkspace.id}/${selectedKnowledgeBase.id}`}
            workspaceName={selectedWorkspace.name} knowledgeBaseName={selectedKnowledgeBase.name}
            activity={busy === 'upload' ? 'uploading' : busy !== null || !!error ? 'blocked' : 'idle'}
            outcome={uploadOutcome} onUpload={file => void upload(file)} onCancel={stopWaitingForUpload}
            canContinue={busy === null} onContinue={continueUploadedDocument} />
        </DocumentList> : selectedWorkspace ? <section aria-labelledby="knowledge-base-title">
          <button className="button secondary back-button" disabled={busy === 'logout' || busy === 'resource-create'}
            onClick={backToWorkspaces}>返回工作空间</button>
          <div className="page-heading">
            <div><p className="eyebrow">工作空间：<strong>{selectedWorkspace.name}</strong></p>
              <h1 id="knowledge-base-title">知识库</h1>
              <p className="intro">选择一个知识库进入文档管理与引用问答工作台。</p></div>
            <button className="button secondary" disabled={busy !== null}
              onClick={() => void openWorkspace(selectedWorkspace, knowledgeBaseOffset)}>刷新列表</button>
          </div>
          <ResourceCreate key={selectedWorkspace.id} kind="知识库" disabled={busy !== null}
            notice={resourceNotice} onCreate={name => void createDirectory(name)} />
          {error && <div className="list-error">
            <p className="message error" role="alert">{error}</p>
            <button className="button secondary" disabled={busy !== null}
              onClick={() => void openWorkspace(selectedWorkspace, knowledgeBaseOffset)}>重试加载</button>
          </div>}
          {busy === 'knowledge-bases' ? <p className="message" role="status">正在读取知识库…</p>
            : busy === 'logout' ? <p className="message" role="status">正在确认退出…</p>
            : error ? null : knowledgeBases.length === 0 ? <div className="empty-state">
              <h2>{knowledgeBaseOffset === 0 ? '该工作空间暂无知识库' : '本页没有知识库'}</h2><p>可创建知识库，或返回上一页查看。</p></div>
            : <><p className="page-caption">当前页 · {knowledgeBases.length} 个知识库</p>
              <ul className="workspace-list">{knowledgeBases.map(knowledgeBase =>
                <li className="workspace-card" key={knowledgeBase.id}>
                  <span className="workspace-symbol" aria-hidden="true">K</span>
                  <div><h2>{knowledgeBase.name}</h2>
                    <button className="button secondary card-entry" aria-label={`查看${knowledgeBase.name}的文档`}
                      disabled={busy !== null}
                      onClick={() => void openKnowledgeBase(knowledgeBase)}>查看文档</button></div>
                </li>,
              )}</ul>
            </>}
          <DirectoryPagination offset={knowledgeBaseOffset} count={knowledgeBases.length} disabled={busy !== null}
            onPage={offset => void openWorkspace(selectedWorkspace, offset)} />
        </section> : <section aria-labelledby="workspace-title">
          <div className="page-heading">
            <div><p className="eyebrow">工作空间</p><h1 id="workspace-title">你的工作空间</h1>
              <p className="intro">选择一个工作空间开始管理文档或进行可溯源问答。</p></div>
            <button className="button secondary" disabled={busy !== null}
              onClick={() => void refresh()}>刷新列表</button>
          </div>
          <ResourceCreate kind="工作空间" disabled={busy !== null} notice={resourceNotice}
            onCreate={name => void createDirectory(name)} />
          {error && <p className="message error" role="alert">{error}</p>}
          {busy === 'workspaces' ? <p className="message" role="status">正在读取工作空间…</p>
            : error ? null : workspaces.length === 0 ? <div className="empty-state"><h2>{workspaceOffset === 0 ? '暂无可访问的工作空间' : '本页没有工作空间'}</h2>
              <p>可以创建自己的工作空间，或联系工作空间所有者添加成员。</p></div>
            : <><p className="page-caption">当前页 · {workspaces.length} 个工作空间</p>
              <ul className="workspace-list">{workspaces.map(workspace =>
                <li className="workspace-card" key={workspace.id}>
                  <span className="workspace-symbol" aria-hidden="true">W</span>
                  <div><h2>{workspace.name}</h2><p>已授权访问</p>
                    <button className="button secondary card-entry" aria-label={`进入${workspace.name}`}
                      disabled={busy !== null} onClick={() => void openWorkspace(workspace)}>进入知识库</button></div>
                </li>,
              )}</ul>
            </>}
          <DirectoryPagination offset={workspaceOffset} count={workspaces.length} disabled={busy !== null}
            onPage={offset => void refresh(offset)} />
        </section>}
      </main>
      </div>
      <footer>CiteFlow · Grounded Agent Runtime &amp; Evaluation Harness</footer>
    </div>
  );
}
